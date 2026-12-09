"""Contracts for GitHub Actions workflow policy and release safety."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import cast

import pytest
import yaml

pytestmark = pytest.mark.topology_contract


class _GitHubActionsLoader(yaml.SafeLoader):
    """YAML loader that keeps GitHub's `on` key as a string."""


_GitHubActionsLoader.yaml_implicit_resolvers = {
    key: [resolver for resolver in resolvers if resolver[0] != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def _as_mapping(value: object, *, context: str) -> dict[str, object]:
    """Returns a typed mapping or fails with workflow context."""
    if not isinstance(value, dict):
        raise AssertionError(f"{context} should be a mapping.")
    if not all(isinstance(key, str) for key in value):
        raise AssertionError(f"{context} should have string keys.")
    return cast(dict[str, object], value)


def _as_sequence(value: object, *, context: str) -> list[object]:
    """Returns a typed sequence or fails with workflow context."""
    if not isinstance(value, list):
        raise AssertionError(f"{context} should be a sequence.")
    return value


def _workflow(repo_root: Path, workflow_name: str) -> dict[str, object]:
    """Loads one GitHub Actions workflow."""
    workflow_path = repo_root / ".github" / "workflows" / workflow_name
    loaded = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=_GitHubActionsLoader)
    return _as_mapping(loaded, context=workflow_name)


def _jobs(workflow: dict[str, object]) -> dict[str, object]:
    """Returns a workflow's jobs mapping."""
    return _as_mapping(workflow["jobs"], context="jobs")


def _job(workflow: dict[str, object], job_id: str) -> dict[str, object]:
    """Returns one workflow job by id."""
    return _as_mapping(_jobs(workflow)[job_id], context=f"job {job_id}")


def _steps(job: dict[str, object]) -> list[dict[str, object]]:
    """Returns typed steps for a normal job."""
    return [
        _as_mapping(step, context="step") for step in _as_sequence(job["steps"], context="steps")
    ]


def _needs(job: dict[str, object]) -> set[str]:
    """Normalizes a job's needs value into a set of job ids."""
    needs = job.get("needs", [])
    if isinstance(needs, str):
        return {needs}
    return {str(need) for need in _as_sequence(needs, context="needs")}


def _run_commands(job: dict[str, object]) -> str:
    """Concatenates shell snippets from one job."""
    return "\n".join(str(step["run"]) for step in _steps(job) if "run" in step)


def _step_by_name(job: dict[str, object], step_name: str) -> dict[str, object]:
    """Returns one workflow step by display name."""
    for step in _steps(job):
        if step.get("name") == step_name:
            return step
    raise AssertionError(f"Missing workflow step: {step_name}")


def _event_names(workflow: dict[str, object]) -> set[str]:
    """Returns event names from one workflow trigger block."""
    trigger = workflow["on"]
    if isinstance(trigger, str):
        return {trigger}
    if isinstance(trigger, list):
        return {str(event_name) for event_name in trigger}
    return set(_as_mapping(trigger, context="on"))


def _uses_action_major(step: dict[str, object], action: str, major: int) -> bool:
    """Checks a step pins `action` to `major`, tolerating Dependabot minor/patch bumps."""
    pattern = rf"{re.escape(action)}@v{major}(?:\.\d+){{0,2}}"
    return re.fullmatch(pattern, str(step.get("uses", ""))) is not None


def _workflow_paths(repo_root: Path) -> list[Path]:
    """Returns all workflow YAML files."""
    workflows_dir = repo_root / ".github" / "workflows"
    return sorted([*workflows_dir.glob("*.yml"), *workflows_dir.glob("*.yaml")])


def test_no_workflow_uses_pull_request_target(repo_root: Path) -> None:
    """Workflows should not run untrusted pull requests with privileged semantics."""
    offenders: list[str] = []
    for workflow_path in _workflow_paths(repo_root):
        workflow = _workflow(repo_root, workflow_path.name)
        if "pull_request_target" in _event_names(workflow):
            offenders.append(workflow_path.name)

    assert offenders == []


def test_workflow_permissions_are_least_privilege(repo_root: Path) -> None:
    """Workflow permissions should stay explicit and narrow."""
    expected_permissions = {
        "attribution-guard.yml": {"contents": "read", "pull-requests": "read"},
        "ci.yml": {"contents": "read"},
        "codeql.yml": {"actions": "read", "contents": "read", "security-events": "write"},
        "darwin-x86_64-validation.yml": {"contents": "read"},
        "dependency-review.yml": {"contents": "read", "pull-requests": "read"},
        "full-dataset-quality-gate-regression.yml": {"contents": "read"},
        "linux-python-3_13-cli-validation.yml": {"contents": "read"},
        "linux-selfhosted-gpu-validation.yml": {"contents": "read"},
        "macos15-mps-validation.yml": {"contents": "read"},
        "python-publish-testpypi.yml": {"contents": "read"},
        "python-publish.yml": {"contents": "read"},
        "scorecard.yml": {"contents": "read"},
    }

    assert {path.name for path in _workflow_paths(repo_root)} == set(expected_permissions)

    for workflow_name, expected in expected_permissions.items():
        workflow = _workflow(repo_root, workflow_name)
        assert (
            _as_mapping(workflow["permissions"], context=f"{workflow_name} permissions") == expected
        )

        for job_id, raw_job in _jobs(workflow).items():
            job = _as_mapping(raw_job, context=f"{workflow_name}:{job_id}")
            raw_permissions = job.get("permissions")
            if raw_permissions is None:
                continue
            permissions = _as_mapping(
                raw_permissions, context=f"{workflow_name}:{job_id} permissions"
            )
            if permissions.get("id-token") == "write":
                assert workflow_name in {"python-publish.yml", "python-publish-testpypi.yml"}
                assert job_id.startswith("publish-to-")


def test_action_refs_do_not_use_default_branch_refs(repo_root: Path) -> None:
    """Action refs should avoid mutable default branches."""
    offenders: list[str] = []
    for workflow_path in _workflow_paths(repo_root):
        workflow = _workflow(repo_root, workflow_path.name)
        for job_id, raw_job in _jobs(workflow).items():
            job = _as_mapping(raw_job, context=f"{workflow_path.name}:{job_id}")
            for step in _steps(job) if "steps" in job else []:
                uses = step.get("uses")
                if not isinstance(uses, str) or uses.startswith("./"):
                    continue
                if "@" not in uses:
                    offenders.append(f"{workflow_path.name}:{job_id}:{uses}")
                    continue
                ref = uses.rsplit("@", maxsplit=1)[1]
                if ref in {"main", "master", "HEAD"}:
                    offenders.append(f"{workflow_path.name}:{job_id}:{uses}")

    assert offenders == []


def test_all_external_actions_are_pinned_to_full_commit_shas(repo_root: Path) -> None:
    """Third-party actions must use immutable commit references with version comments."""
    offenders: list[str] = []
    for workflow_path in _workflow_paths(repo_root):
        for line_number, line in enumerate(
            workflow_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            match = re.search(r"\buses:\s*([^\s#]+)(?:\s+#\s*(.*))?$", line)
            if match is None:
                continue
            uses, comment = match.groups()
            if uses.startswith("./"):
                continue
            ref = uses.rsplit("@", maxsplit=1)[-1]
            if not re.fullmatch(r"[0-9a-f]{40}", ref) or not re.fullmatch(
                r"v\d+(?:\.\d+){0,2}", (comment or "").strip()
            ):
                offenders.append(f"{workflow_path.name}:{line_number}:{uses}")

    assert offenders == []


def test_checkout_steps_do_not_persist_credentials(repo_root: Path) -> None:
    """Checkout credentials stay out of local Git configuration."""
    offenders: list[str] = []
    for workflow_path in _workflow_paths(repo_root):
        workflow = _workflow(repo_root, workflow_path.name)
        for job_id, raw_job in _jobs(workflow).items():
            job = _as_mapping(raw_job, context=f"{workflow_path.name}:{job_id}")
            for step in _steps(job) if "steps" in job else []:
                uses = step.get("uses")
                if isinstance(uses, str) and uses.startswith("actions/checkout@"):
                    options = _as_mapping(step.get("with", {}), context="checkout with")
                    if options.get("persist-credentials") != "false":
                        offenders.append(f"{workflow_path.name}:{job_id}:{step.get('name', '')}")

    assert offenders == []


def test_event_payloads_are_not_interpolated_into_shell_bodies(repo_root: Path) -> None:
    """Event payload data must enter shell steps through environment variables."""
    offenders: list[str] = []
    expression = re.compile(r"\$\{\{\s*github\.event(?:\.|\[)")
    for workflow_path in _workflow_paths(repo_root):
        workflow = _workflow(repo_root, workflow_path.name)
        for job_id, raw_job in _jobs(workflow).items():
            job = _as_mapping(raw_job, context=f"{workflow_path.name}:{job_id}")
            for step in _steps(job) if "steps" in job else []:
                if "run" in step and expression.search(str(step["run"])):
                    offenders.append(f"{workflow_path.name}:{job_id}:{step.get('name', '')}")

    assert offenders == []


@pytest.mark.parametrize("workflow_name", ["python-publish.yml", "python-publish-testpypi.yml"])
def test_publish_workflows_require_successful_main_ci_for_release_sha(
    repo_root: Path, workflow_name: str
) -> None:
    """A successful unrelated CI run cannot satisfy the release gate."""
    workflow = _workflow(repo_root, workflow_name)
    verify_ci = _job(workflow, "verify-ci")
    check = _step_by_name(verify_ci, "Require successful main CI for this exact commit")

    assert (
        "${{ steps.sha.outputs.head_sha }}"
        == _as_mapping(check["env"], context="exact CI check environment")["CI_HEAD_SHA"]
    )
    run = str(check["run"])
    for requirement in (
        "actions/workflows/ci.yml/runs",
        "head_sha=${CI_HEAD_SHA}",
        ".head_sha == env.CI_HEAD_SHA",
        '.head_branch == "main"',
        '.event == "push"',
        '.conclusion == "success"',
        "--paginate",
    ):
        assert requirement in run


def test_ci_required_aggregate_covers_all_critical_gates(repo_root: Path) -> None:
    """Default CI should expose one stable always-reporting required check."""
    workflow = _workflow(repo_root, "ci.yml")
    jobs = _jobs(workflow)

    assert {
        "changes",
        "code-quality",
        "resolve",
        "tests",
        "coverage",
        "contract-gates",
        "build",
        "core-install",
        "medium-onnx-install",
        "required-ci",
    }.issubset(set(jobs))

    required_ci = _job(workflow, "required-ci")
    assert _needs(required_ci) == {
        "changes",
        "code-quality",
        "resolve",
        "tests",
        "coverage",
        "contract-gates",
        "build",
        "core-install",
        "medium-onnx-install",
    }
    assert "always()" in str(required_ci["if"])

    gate_script = _run_commands(required_ci)
    for result_name in (
        "CODE_QUALITY_RESULT",
        "RESOLVE_RESULT",
        "TESTS_RESULT",
        "COVERAGE_RESULT",
        "CONTRACT_GATES_RESULT",
        "BUILD_RESULT",
        "CORE_INSTALL_RESULT",
        "MEDIUM_ONNX_INSTALL_RESULT",
    ):
        assert result_name in gate_script
    assert "docs_only_pull_request" in gate_script
    assert "GITHUB_STEP_SUMMARY" in gate_script


def test_medium_onnx_install_job_runs_the_check_on_python_312(repo_root: Path) -> None:
    """The medium-onnx-install job must run the check script with its interpreter."""
    job = _job(_workflow(repo_root, "ci.yml"), "medium-onnx-install")
    setup_python = _step_by_name(job, "Set up Python")
    assert setup_python["id"] == "onnx-python"
    assert _as_mapping(setup_python["with"], context="Set up Python with") == {
        "python-version": "3.12"
    }
    check = _step_by_name(job, "Check the medium-onnx install from the built wheel")
    assert str(check["run"]).strip() == (
        './scripts/workflows/check_medium_onnx_install.sh "${{ steps.onnx-python.outputs.python-path }}"'
    )


def test_core_install_job_runs_the_check_on_each_supported_python(repo_root: Path) -> None:
    """The core-install job must run the check script with its matrix interpreter."""
    core_install = _job(_workflow(repo_root, "ci.yml"), "core-install")
    strategy = _as_mapping(core_install["strategy"], context="core-install strategy")
    matrix = _as_mapping(strategy["matrix"], context="core-install matrix")
    assert matrix == {"python-version": ["3.12", "3.13"]}

    setup_python = _step_by_name(core_install, "Set up Python")
    assert setup_python["id"] == "core-python"
    assert _as_mapping(setup_python["with"], context="Set up Python with") == {
        "python-version": "${{ matrix.python-version }}"
    }
    python_path = '"${{ steps.core-python.outputs.python-path }}"'
    check = _step_by_name(core_install, "Check the core install from the built wheel")
    assert str(check["run"]).strip() == f"./scripts/workflows/check_core_install.sh {python_path}"
    reference = _step_by_name(core_install, "Compare scores with the locked environment")
    assert "continue-on-error" not in reference
    assert str(reference["run"]).strip() == (
        f"./scripts/workflows/check_core_install.sh --reference {python_path}"
    )
    assert reference["id"] == "core-reference"
    result_file = "${{ runner.temp }}/core-reference.txt"
    reference_env = _as_mapping(reference["env"], context="reference env")
    assert reference_env == {"CORE_INSTALL_REFERENCE_RESULT": result_file}

    steps = _steps(core_install)
    report = _step_by_name(core_install, "Report the score comparison")
    assert steps.index(report) == steps.index(reference) + 1
    assert report["if"] == "always()"
    assert _as_mapping(report["env"], context="report env") == {
        "OUTCOME": "${{ steps.core-reference.outcome }}",
        "PYTHON_VERSION": "${{ matrix.python-version }}",
        "RESULT_FILE": result_file,
    }
    report_run = str(report["run"])
    assert '>> "$GITHUB_STEP_SUMMARY"' in report_run
    assert "failure)" in report_run and "allowed" not in report_run


_AGGREGATE_GATES = (
    "CODE_QUALITY_RESULT",
    "RESOLVE_RESULT",
    "TESTS_RESULT",
    "COVERAGE_RESULT",
    "CONTRACT_GATES_RESULT",
    "BUILD_RESULT",
    "CORE_INSTALL_RESULT",
    "MEDIUM_ONNX_INSTALL_RESULT",
)


def _run_aggregate(
    repo_root: Path, tmp_path: Path, results: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    script = str(
        _step_by_name(
            _job(_workflow(repo_root, "ci.yml"), "required-ci"), "Evaluate required CI gates"
        )["run"]
    )
    environment = {
        "PATH": "/usr/bin:/bin",
        "RUN_FULL": "true",
        "DOCS_ONLY": "false",
        "CLASSIFIER_REASON": "full_ci_required",
        "CHANGES_RESULT": "success",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        **{gate: "success" for gate in _AGGREGATE_GATES},
        **results,
    }
    return subprocess.run(
        ["bash", "-e", "-c", script], env=environment, text=True, capture_output=True, check=False
    )


def test_ci_required_aggregate_fails_when_any_gate_fails(repo_root: Path, tmp_path: Path) -> None:
    """Executes the aggregate shell: all gates passing succeeds, any one failing or skipped fails."""
    assert _run_aggregate(repo_root, tmp_path, {}).returncode == 0
    for gate in ("CHANGES_RESULT", *_AGGREGATE_GATES):
        for result in ("failure", "skipped", "cancelled"):
            completed = _run_aggregate(repo_root, tmp_path, {gate: result})
            assert completed.returncode != 0, f"aggregate passed with {gate}={result}"


def test_no_ci_job_or_step_is_allowed_to_fail(repo_root: Path) -> None:
    """Every job and step of ci.yml fails the run when it fails."""
    allowed = []
    for job_id, job in _jobs(_workflow(repo_root, "ci.yml")).items():
        job_mapping = _as_mapping(job, context=f"job {job_id}")
        if "continue-on-error" in job_mapping:
            allowed.append(job_id)
        for step in _steps(job_mapping) if "steps" in job_mapping else []:
            if "continue-on-error" in step:
                allowed.append(f"{job_id}:{step.get('name')}:{step['continue-on-error']}")
    assert allowed == []


def test_ci_visibility_and_lock_controls_are_wired(repo_root: Path) -> None:
    """Default CI should run lock, workflow, report, and artifact visibility controls."""
    workflow = _workflow(repo_root, "ci.yml")
    assert "workflow_dispatch" in _event_names(workflow)

    code_quality_commands = _run_commands(_job(workflow, "code-quality"))
    assert "make lock-check" in code_quality_commands
    assert "make type-completeness" in code_quality_commands
    assert "make ci-contracts" in code_quality_commands
    assert "make workflow-lint" in code_quality_commands

    test_commands = _run_commands(_job(workflow, "tests"))
    assert "--junitxml=reports/pytest/pytest-${{ matrix.python-version }}.xml" in test_commands
    assert (
        repo_root / "tests/suites/integration/architecture/test_public_api_snapshot.py"
    ).exists()

    coverage_job = _job(workflow, "coverage")
    assert "make test-cov" in _run_commands(coverage_job)
    assert any(
        step.get("uses") == "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
        for step in _steps(coverage_job)
    )

    build_job = _job(workflow, "build")
    build_commands = _run_commands(build_job)
    assert "uv build" in build_commands
    assert "uvx --from twine twine check --strict dist/*" in build_commands
    assert any(
        step.get("uses") == "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
        for step in _steps(build_job)
    )


def test_changelog_fragments_are_checked_in_prepush_and_guarded_on_pull_requests(
    repo_root: Path,
) -> None:
    """Fragments are validated by the pre-push stage CI runs, and library PRs need an entry."""
    pre_commit = yaml.safe_load((repo_root / ".pre-commit-config.yaml").read_text("utf-8"))
    hooks = [hook for repo in pre_commit["repos"] for hook in repo["hooks"]]
    fragment_hook = next(hook for hook in hooks if hook["id"] == "changelog-fragments")
    assert fragment_hook["entry"] == "python scripts/assemble_changelog.py --check"
    assert fragment_hook["stages"] == ["pre-push"]
    assert fragment_hook["always_run"] is True

    workflow = _workflow(repo_root, "ci.yml")
    code_quality = _job(workflow, "code-quality")
    assert "make prepush-check" in _run_commands(code_quality)
    checkout = next(
        step
        for step in _steps(code_quality)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    assert _as_mapping(checkout["with"], context="checkout with")["fetch-depth"] == 0
    guard = _step_by_name(code_quality, "Require a changelog entry for library changes")
    assert guard["if"] == "github.event_name == 'pull_request'"
    assert "scripts/assemble_changelog.py --guard" in str(guard["run"])
    assert '--base "$CI_BASE_SHA" --head "$CI_HEAD_SHA"' in str(guard["run"])


def test_changelog_guard_failure_does_not_skip_test_jobs(repo_root: Path) -> None:
    """A missing changelog entry must not hide test results: no test job waits on the guard."""
    jobs = _jobs(_workflow(repo_root, "ci.yml"))
    guard_name = "Require a changelog entry for library changes"
    guard_jobs = {
        job_id
        for job_id, job in jobs.items()
        if any(
            step.get("name") == guard_name
            for step in _steps(_as_mapping(job, context=f"job {job_id}"))
        )
    }
    assert guard_jobs == {"code-quality"}

    def upstream(job_id: str) -> set[str]:
        direct = _needs(_as_mapping(jobs[job_id], context=f"job {job_id}"))
        return direct.union(*(upstream(need) for need in direct))

    for job_id in ("tests", "coverage", "contract-gates", "build"):
        assert not guard_jobs & upstream(job_id), f"{job_id} waits on the changelog guard"
        condition = str(_as_mapping(jobs[job_id], context=f"job {job_id}").get("if", ""))
        assert "code-quality" not in condition


def test_accurate_research_smokes_pass_github_token_to_torch_hub(repo_root: Path) -> None:
    """Accurate-research VAD should avoid unauthenticated `torch.hub` API rate limits."""
    expectations = (
        (
            "linux-python-3_13-cli-validation.yml",
            "linux-py313-profile-smoke",
            "Accurate-research profile train and predict (compatibility smoke)",
        ),
        (
            "linux-selfhosted-gpu-validation.yml",
            "cuda-selfhosted-profile-smoke",
            "Accurate-research profile train and predict (optional)",
        ),
        (
            "linux-selfhosted-gpu-validation.yml",
            "xpu-selfhosted-profile-smoke",
            "Accurate-research profile train and predict (optional)",
        ),
        (
            "macos15-mps-validation.yml",
            "macos15-mps-profile-smoke",
            "Accurate-research profile train and predict (optional)",
        ),
    )

    for workflow_name, job_id, step_name in expectations:
        workflow = _workflow(repo_root, workflow_name)
        step = _step_by_name(_job(workflow, job_id), step_name)
        env = _as_mapping(step["env"], context=f"{workflow_name}:{job_id}:{step_name} env")

        assert env["GITHUB_TOKEN"] == "${{ github.token }}"


def test_dependency_review_and_update_automation_are_advisory(repo_root: Path) -> None:
    """Dependency review starts advisory and Dependabot covers uv plus actions."""
    workflow = _workflow(repo_root, "dependency-review.yml")
    review_job = _job(workflow, "dependency-review")
    review_steps = _steps(review_job)
    review_step = next(step for step in review_steps if step.get("id") == "dependency-review")

    assert review_step["uses"] == (
        "actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec"
    )
    assert review_step["continue-on-error"] == "true"
    assert "critical" in str(review_step["with"])

    dependabot = yaml.safe_load(
        (repo_root / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )
    updates = _as_sequence(
        _as_mapping(dependabot, context="dependabot")["updates"], context="updates"
    )
    ecosystems = {
        _as_mapping(update, context="dependabot update")["package-ecosystem"] for update in updates
    }
    assert {"uv", "github-actions"}.issubset(ecosystems)


def test_advisory_code_scanning_and_scorecard_are_configured(repo_root: Path) -> None:
    """CodeQL and Scorecard should be visible without becoming required checks."""
    codeql = _workflow(repo_root, "codeql.yml")
    assert {"pull_request", "push", "schedule", "workflow_dispatch"}.issubset(_event_names(codeql))
    codeql_commands = "\n".join(
        str(step.get("uses", "")) for step in _steps(_job(codeql, "analyze"))
    )
    # Pinned by commit, and init and analyze must come from the same CodeQL release.
    pins = dict(
        re.findall(r"^github/codeql-action/(init|analyze)@([0-9a-f]{40})$", codeql_commands, re.M)
    )
    assert set(pins) == {"init", "analyze"}, codeql_commands
    assert pins["init"] == pins["analyze"], pins

    scorecard = _workflow(repo_root, "scorecard.yml")
    assert {"schedule", "workflow_dispatch"} == _event_names(scorecard)
    scorecard_steps = _steps(_job(scorecard, "scorecard"))
    assert any(
        step.get("uses") == "ossf/scorecard-action@23f22cd43608bae7a1f1fa2603d7314dee9538a5"
        for step in scorecard_steps
    )


def test_attribution_guard_is_a_standalone_metadata_gate(repo_root: Path) -> None:
    """The guard must re-run on PR metadata events and stay outside the CI aggregate."""
    workflow = _workflow(repo_root, "attribution-guard.yml")
    triggers = _as_mapping(workflow["on"], context="attribution-guard triggers")
    pull_request = _as_mapping(triggers["pull_request"], context="pull_request trigger")
    push = _as_mapping(triggers["push"], context="push trigger")

    assert set(triggers) == {"pull_request", "push"}
    assert set(_as_sequence(pull_request["types"], context="pull_request types")) == {
        "opened",
        "reopened",
        "synchronize",
        "edited",
        "labeled",
        "unlabeled",
        "ready_for_review",
    }
    assert _as_sequence(push["branches"], context="push branches") == ["main"]
    for trigger in (pull_request, push):
        assert not {"paths", "paths-ignore", "branches-ignore"} & set(trigger)

    jobs = _jobs(workflow)
    assert set(jobs) == {"attribution-guard"}
    job = _job(workflow, "attribution-guard")
    assert job["name"] == "Attribution Guard"
    assert "if" not in job
    assert "continue-on-error" not in job
    steps = _steps(job)
    checkouts = [
        step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts
    for step in checkouts:
        assert (
            _as_mapping(step["with"], context="checkout inputs")["persist-credentials"] == "false"
        )
    assert not any("continue-on-error" in step for step in steps)
    assert "pull-request --repo" in _run_commands(job)
    assert "push --before" in _run_commands(job)

    ci_jobs = _jobs(_workflow(repo_root, "ci.yml"))
    assert "attribution-guard" not in ci_jobs
    assert "attribution-guard" not in _needs(_job(_workflow(repo_root, "ci.yml"), "required-ci"))


_RUNBOOK = Path("docs") / "release-and-rollback.md"
_RELEASE_PAGE = "Publishing a Release page"
_PACKAGE_INDEX = "Future PyPI / TestPyPI publication (not active)"
_PUBLISH_COMMAND = re.compile(r"\bgh\s+release\s+(?:create|edit)\b|\breleases\b.*-X\s*POST")
_GH_COMMAND = re.compile(r"\bgh\s+(?:api|release|run|variable|workflow)\b[^`\n]*")
_PUBLISH_VERB = re.compile(r"\bpublish(?:es|ed|ing)?\b(?!\s+(?:workflows?|to)\b)", re.IGNORECASE)
_PROHIBITION = re.compile(r"\b(?:publish no|do not publish|never publish|not be published)\b", re.I)
_BYPASS = re.compile(
    r"\b(?:without|skip\w*|bypass\w*|omit\w*|ignor\w*|hurry|regardless|optional\w*|"
    r"need not|no need|instead of)\b",
    re.IGNORECASE,
)


def _runbook_sections(text: str) -> dict[str, str]:
    """Splits the release runbook into its `## ` sections, keyed by heading."""
    sections: dict[str, str] = {}
    heading = ""
    for line in text.splitlines(keepends=True):
        if line.startswith("## "):
            heading = line[3:].strip()
            sections[heading] = ""
        else:
            sections[heading] = sections.get(heading, "") + line
    return sections


def _bash_blocks(markdown: str) -> list[list[str]]:
    """Returns each fenced bash block as logical lines, continuation lines joined."""
    blocks: list[list[str]] = []
    for body in re.findall(r"```bash\n(.*?)\n\s*```", markdown, re.DOTALL):
        joined = re.sub(r"[ \t]*\\\n[ \t]*", " ", body)
        blocks.append([line.strip() for line in joined.splitlines() if line.strip()])
    return blocks


def _prose_sentences(markdown: str) -> list[str]:
    """Returns the sentences outside code blocks and headings, whitespace collapsed."""
    prose = re.sub(r"```.*?```", " ", markdown, flags=re.DOTALL)
    prose = "\n".join(line for line in prose.splitlines() if not line.startswith("#"))
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(prose.split())) if s]


def _release_page_policy_violations(text: str, release_workflows: list[str]) -> list[str]:
    """Checks the runbook's publication instructions and shell blocks."""
    violations: list[str] = []
    sections = _runbook_sections(text)
    if _RELEASE_PAGE not in sections:
        return [f"missing section: {_RELEASE_PAGE}"]
    release_page = sections[_RELEASE_PAGE]
    steps = re.split(r"\n(?=\d\. )", release_page)
    precondition_blocks = _bash_blocks(steps[1]) if len(steps) > 1 else []
    if len(precondition_blocks) != 1:
        return ["step 1 must have a single precondition block"]
    precondition = precondition_blocks[0]
    for name in release_workflows:
        check = f"gh api --hostname github.com repos/jsugg/ser/actions/workflows/{name} --jq .state"
        assignment = re.search(
            rf'^(\w+)="\$\({re.escape(check)}\)" &&$', "\n".join(precondition), re.M
        )
        if assignment is None:
            violations.append(f"step 1 lacks {check!r}")
        else:
            comparison = f'test "${assignment[1]}" = disabled_manually &&'
            if comparison not in precondition[precondition.index(assignment[0]) + 1 :]:
                violations.append(f"step 1 must require {name} to be disabled_manually")
    variable_checks = [
        'allow_vars="$(gh variable list --repo github.com/jsugg/ser --json name '
        '--jq \'.[].name | select(. == "SER_ALLOW_PYPI_PUBLISH" or . == "SER_ALLOW_TESTPYPI_PUBLISH")\')" &&',
        'test -z "$allow_vars" &&',
        'echo "PRECONDITION OK"',
    ]
    if precondition[-3:] != variable_checks:
        violations.append("step 1 must check both publishing variables before reporting success")

    run_check = (
        " ".join(line for block in _bash_blocks(steps[5]) for line in block)
        if len(steps) > 5
        else ""
    )
    for required in (
        'gh run list --repo github.com/jsugg/ser --event release --branch "$tag" --commit "$commit"',
        '--created ">=$started"',
    ):
        if required not in run_check:
            violations.append(f"step 5 lacks {required!r}")

    for step in steps[1:5]:
        for block in _bash_blocks(step):
            if not all(line.endswith("&&") for line in block[:-1]) or not re.fullmatch(
                r'echo "[A-Z]+ OK"', block[-1]
            ):
                violations.append(f"step block does not stop on failure: {block[0]}")

    for heading, body in sections.items():
        commands = _PUBLISH_COMMAND.findall(body)
        if heading != _RELEASE_PAGE:
            violations += [f"{heading}: publishes outside {_RELEASE_PAGE}" for _ in commands]
        elif (
            len(commands) != 1
            or len(steps) <= 4
            or not any(_PUBLISH_COMMAND.search(" ".join(block)) for block in _bash_blocks(steps[4]))
        ):
            violations.append("the runbook must create the release only in step 4")

    for match in _GH_COMMAND.finditer(text):
        command = match.group(0)
        if len(command.split()) <= 3 and "-" not in command:
            continue
        host = (
            "--hostname github.com"
            if command.split()[1] == "api"
            else "--repo github.com/jsugg/ser"
        )
        if not re.search(rf"\s{re.escape(host)}(?:\s|$)", command):
            violations.append(f"gh command without the public host: {command}")

    for heading, body in sections.items():
        if heading == _PACKAGE_INDEX:
            continue
        for sentence in _prose_sentences(body):
            words = re.sub(r"`[^`]*`", "", sentence)
            if _BYPASS.search(words) and re.search(
                r"\b(?:workflow-state|repository-variable)\b", words, re.I
            ):
                violations.append(f"{heading}: {sentence}")
                continue
            if not _PUBLISH_VERB.search(words) or "release" not in words.lower():
                continue
            gated = "disabled_manually" in sentence or "#publishing-a-release-page" in sentence
            if _BYPASS.search(words) or not (gated or _PROHIBITION.search(words)):
                violations.append(f"{heading}: {sentence}")

    package_index = sections.get(_PACKAGE_INDEX, "")
    for required in ("gh workflow enable --repo github.com/jsugg/ser python-publish.yml", "owner"):
        if required not in package_index:
            violations.append(f"{_PACKAGE_INDEX} lacks {required!r}")
    return violations


def _release_workflows(repo_root: Path) -> list[str]:
    """Names the workflows a published Release page starts when they are enabled."""
    return sorted(
        path.name
        for path in _workflow_paths(repo_root)
        if "release" in _event_names(_workflow(repo_root, path.name))
    )


def test_runbook_publishes_release_pages_only_after_the_disabled_state_check(
    repo_root: Path,
) -> None:
    """Requires the workflow-state and variable checks before the Release page is published."""
    release_workflows = _release_workflows(repo_root)
    assert {"python-publish.yml", "python-publish-testpypi.yml"} <= set(release_workflows)
    text = (repo_root / _RUNBOOK).read_text(encoding="utf-8")

    assert _release_page_policy_violations(text, release_workflows) == []


_HURRY = (
    "When in a hurry, a maintainer may publish a Release page without running the "
    "workflow-state or repository-variable checks."
)
_TAGGING_STEP_6 = (
    "6. Publish the tag's Release page as described in\n"
    "   [Publishing a Release page](#publishing-a-release-page)."
)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("\n1. Precondition.", f"\n{_HURRY}\n\n1. Precondition.", id="hurry-exception"),
        pytest.param(
            "\n1. Precondition.",
            "\nThe workflow-state and repository-variable checks are optional in an emergency."
            "\n\n1. Precondition.",
            id="optional-checks-in-prose",
        ),
        pytest.param(
            _TAGGING_STEP_6,
            "6. Publish a GitHub Release for the tag.",
            id="publish-in-tagging-prose",
        ),
        pytest.param(
            _TAGGING_STEP_6,
            "6. Publish the Release page: `gh release create --repo github.com/jsugg/ser vX.Y.Z`.",
            id="publish-command-in-tagging",
        ),
        pytest.param(
            "Publish no Release page unless",
            "You may skip the check and publish the Release page; otherwise publish no Release "
            "page unless",
            id="bypass-in-emergency",
        ),
        pytest.param(
            '"$(gh api --hostname github.com repos/jsugg/ser/actions/workflows/python-publish.yml '
            '--jq .state)"',
            "disabled_manually",
            id="drop-pypi-state-check",
        ),
        pytest.param(
            '. == "SER_ALLOW_TESTPYPI_PUBLISH"', '. == "SER_ALLOW_OTHER"', id="drop-variable-check"
        ),
        pytest.param('test "$pypi_state" = disabled_manually', "true", id="ignore-pypi-state"),
        pytest.param('test -z "$allow_vars"', "true", id="ignore-publish-variables"),
        pytest.param(
            'echo "PRECONDITION OK"',
            'gh release create vX.Y.Z --repo github.com/jsugg/ser &&\n   echo "PRECONDITION OK"',
            id="publish-from-precondition",
        ),
        pytest.param(
            "gh run list --repo github.com/jsugg/ser --workflow ci.yml",
            "gh run list --repo jsugg/ser --workflow ci.yml",
            id="command-without-public-host",
        ),
        pytest.param('echo "PRECONDITION OK"', 'echo "checked"', id="precondition-never-says-ok"),
        pytest.param(
            '"$work/dist/ser-X.Y.Z.tar.gz" &&\n   echo "RELEASE OK"',
            '"$work/dist/ser-X.Y.Z.tar.gz"\n   echo "RELEASE OK"',
            id="fail-open",
        ),
        pytest.param("--event release", "--event push", id="no-release-run-check"),
        pytest.param('--created ">=$started"', "", id="check-historical-runs"),
    ],
)
def test_runbook_policy_rejects_release_pages_without_the_check(
    repo_root: Path, old: str, new: str
) -> None:
    """Each edit weakens a release check or permits an unsafe publication path."""
    release_workflows = _release_workflows(repo_root)
    text = (repo_root / _RUNBOOK).read_text(encoding="utf-8")
    assert old in text

    assert _release_page_policy_violations(text.replace(old, new, 1), release_workflows) != []


def test_runbook_policy_covers_every_release_workflow(repo_root: Path) -> None:
    """A new release-triggered workflow must get its own state check in step 1."""
    text = (repo_root / _RUNBOOK).read_text(encoding="utf-8")

    assert _release_page_policy_violations(text, [*_release_workflows(repo_root), "ci.yml"]) == [
        "step 1 lacks 'gh api --hostname github.com repos/jsugg/ser/actions/workflows/ci.yml "
        "--jq .state'"
    ]


def test_runbook_build_stops_when_checkout_status_fails(repo_root: Path) -> None:
    text = (repo_root / _RUNBOOK).read_text(encoding="utf-8")
    _, build, *_ = _bash_blocks(_runbook_sections(text)[_RELEASE_PAGE])
    commands = """
mktemp() { echo scratch; }
git() {
    case "$*" in
        *clone*) return 0 ;;
        *rev-parse*) echo matching-sha ;;
        *status*) echo 'could not read checkout status' >&2; return 1 ;;
    esac
}
uv() { echo 'build started'; }
"""
    result = subprocess.run(
        ["bash", "-c", commands + "\n".join(build)], capture_output=True, text=True, check=False
    )

    assert result.returncode != 0
    assert "could not read checkout status" in result.stderr
    assert "build started" not in result.stdout


def test_runbook_run_check_discards_stdout_on_failure(repo_root: Path) -> None:
    text = (repo_root / _RUNBOOK).read_text(encoding="utf-8")
    *_, run_check = _bash_blocks(_runbook_sections(text)[_RELEASE_PAGE])
    commands = """
sleep() { :; }
gh() { echo '[{"databaseId":1}]'; return 1; }
"""
    result = subprocess.run(
        ["bash", "-c", commands + "\n".join(run_check)], capture_output=True, text=True, check=False
    )

    assert result.returncode != 0
    assert "run list failed" in result.stderr
    assert "databaseId" not in result.stdout
