"""Scoring from archives: ``replay``, ``compare`` and ``select`` never call a model.

A run directory is self-contained besides the bundle: ``inputs/`` holds byte copies of
every card, inventory, plan and status file the run read, ``predictions/`` the archives,
and ``replay.json`` binds them all by SHA-256. Replay re-reads exactly those files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ser._internal.bench.designation import GitRepository, PlanRef
from ser._internal.bench.errors import NOT_IMPLEMENTED


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    report_sha256: str


def scoring_code_sha256() -> str:
    """Identity of the code that turns archives into report bytes.

    Over every ``.py`` and ``.json`` file of the installed ``ser._internal.bench``
    package, in code-point order of its POSIX path relative to the package directory:
    the line ``<sha256 of its bytes> <path>`` LF; the SHA-256 of the concatenated lines.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def replay_run(
    bundle_root: Path, run_dir: Path, out: Path, *, repository: GitRepository | None = None
) -> ReplayOutcome:
    """Rescores ``run_dir`` and writes ``report.json``, ``report.md`` and ``replay.json``.

    The written files are byte-identical to the run's own. ``repository`` is where a
    plan is verified (``designation.source_repository()`` when ``None``; read only for
    a run with a plan). Checks, in order:

    1. ``out`` and ``out.incomplete`` do not exist;
    2. ``replay.json`` is strict JSON and valid; its ``files`` are sorted by name and
       have exactly the roles ``model_card``, ``comparator_card``, three
       ``predictions`` (``PREDICTIONS_FILES``), ``model_inventory`` and
       ``comparator_inventory`` iff that card has an inventory, ``selection_plan`` and
       ``own_recordings`` iff the run had them, and nothing else; ``selection_plan``
       is non-null iff the ``selection_plan`` role is present; each file exists in
       ``run_dir`` with its SHA-256;
    3. with a plan, decision 10: ``read_designated_plan(repository,
       replay.selection_plan, observation_code.commit, observation_code.clean_tree)``
       equals ``inputs/selection-plan.json`` byte for byte (``plan_uncommitted``);
    4. cards load from ``inputs/<role>-card.json`` with ``load_model_card(...,
       inventory_path=inputs/<role>-inventory.jsonl)``; card bytes are never rewritten
       and the paths inside a card are not followed;
    5. the bundle's recomputed digests equal ``replay.json``'s ``bundle``;
    6. every archive's header equals the bundle (id, manifest and ledger SHA-256), its
       card (``ModelIdentityRef``), the configuration's ``input_rate``, and the bound
       call and timeout; its ``code`` equals ``observation_code``, except that a
       ``fast@native`` header may instead have ``code.commit`` equal to
       ``NATIVE_FALLBACK_REVISION`` (when that is not ``None``) with ``clean_tree``
       true, the fallback of protocol 9, which the report flags
       ``confounded_code_revision``; its rows are exactly the ledger's ``test`` rows
       with a non-null label, none missing and none extra. The native archive's code is
       checked on its own: neither its agreement with ``fast@16k`` nor the report's
       flag stands in for it;
    7. with a plan, the run's identity rebuilt from the verified files (bundle digests
       and recomputed ``D_ℓ`` and ``K*_d``; model and comparator cards, their SHA-256
       and the model's ``effective_level``; the archives' call and timeout;
       ``observation_code``) passes ``decision.check_plan_against_run``
       (``plan_mismatch``): the plan's frozen comparator and candidate are the ones the
       archives observed, at the plan's ``code_revision``;
    8. the installed numpy and SER versions equal ``observation_code.numpy_version``
       and ``ser_version``, and ``scoring_code_sha256()`` equals ``replay.json``'s: the
       draws of 8.3 depend on numpy's PCG64 stream and the bytes on the scoring code,
       which another checkout at the same SER version may change.

    The report's ``code`` is ``observation_code``, never the replaying process's.

    Raises:
        OutputExistsError: ``out`` or its staging directory exists.
        RunIntegrityError: ``run_invalid`` for any failed check 2, 4 or 6.
        PlanError: ``plan_uncommitted`` or ``history_incomplete`` (check 3), or
            ``plan_mismatch`` (check 7).
        BundleError: The bundle is not the one the run bound (check 5).
        EnvironmentMismatchError: Check 8.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def compare_runs(
    bundle_root: Path,
    run_a: Path,
    run_b: Path,
    basis: Literal["reference", "common"],
    out: Path,
    *,
    run_log: PlanRef,
    repository: GitRepository | None = None,
) -> str:
    """Descriptive comparison (10.2): unadjusted 95% intervals of the UAR difference on
    ``K*_d`` (``reference``) or ``K_AB`` (``common``). Writes ``comparison.json``;
    returns its SHA-256.

    Refuses an existing ``out`` or ``out.incomplete`` before reading anything, and
    leaves nothing on failure. Then ``runlog.read_run_log(repository, run_log)``
    (``run_log_invalid``; ``history_incomplete`` without complete parent history). Each
    run then passes ``replay_run``'s checks 2 to 8, its ``runlog.line_of_run`` is a line
    of the log and the other run's ``attempt`` is not its own (``run_not_logged``), and
    its ``report.json`` must equal, byte for byte, the report regenerated from its
    archives (``run_invalid``); the comparison reads the regenerated values only. When a run has
    a plan and ``runlog.is_late`` holds for it, every dataset and language entry
    carries the flag ``late_designation``. ``run_log_commit`` and ``run_log_path`` name
    the log read and ``run_log_sha256`` binds the bytes of its blob. ``files`` bind
    everything else read: for each run, ``a/<name>`` or ``b/<name>`` for every file of
    its ``replay.json`` ``files`` (cards, inventories, plan, own recordings, archives),
    ``replay.json`` and ``report.json``; sorted by
    name. Datasets and languages are in code-point order.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def select_candidates(
    bundle_root: Path,
    plan: PlanRef,
    cost_evidence: Path,
    runs: Sequence[Path],
    out: Path,
    *,
    run_log: PlanRef,
    repository: GitRepository | None = None,
) -> str:
    """Confirmatory selection (10.5) over runs made under the designated plan ``plan``.

    Writes ``selection.json``; returns its SHA-256. Order of checks: ``out`` and
    ``out.incomplete`` absent; the plan's bytes from the blob ``plan.commit:plan.path``
    of ``repository`` (``plan_uncommitted`` if it is not a blob of that commit), strict
    JSON, schema-valid, ``check_plan``; the cost evidence (its SHA-256 is the plan's, it
    lists every candidate once); then for each run, before any value of it is read: its
    ``replay.json`` is strict and valid and its ``selection_plan`` is exactly
    ``plan.commit`` and ``plan.path``, and its ``inputs/selection-plan.json`` exists
    with the plan's bytes (``plan_mismatch``: a run made under no plan or under another
    designation, even one with the same bytes); then the run log (decision 10):
    ``runlog.read_run_log(repository, run_log)`` (``run_log_invalid``) and
    ``runlog.is_late(repository, run_log, lines, plan, <the plan>)`` false
    (``late_designation``: a line of the cohort, descriptive or not, was added in a
    commit without ``plan.commit`` as a proper ancestor); then for each run:
    ``replay_run``'s checks 2 to 8, so the observation identities of the model and of
    ``fast@16k`` in the bound archive headers are the plan's (check 7) and the native
    archive's revision is checked on its own (check 6); its ``runlog.line_of_run`` is a
    line of the log and no other run of ``runs`` has its ``attempt``
    (``run_not_logged``); its ``report.json`` equals, byte for byte, the report
    regenerated from its archives (``run_invalid``); finally every plan candidate has
    exactly one run. Eligibility, acceptance and the contrasts come from the regenerated
    reports and archives only. Nothing is left on failure.

    The result does not depend on the order of ``runs``: candidates are in code-point
    order of ``artifact_sha256``; ``comparisons`` hold one entry per unordered pair,
    ``a`` the smaller SHA-256, with the contrasts of protocol 10.2 (``Δ = UAR_a −
    UAR_b``) in the plan's language order, a mixed-unit language's datasets in
    code-point order in its place; ``files`` are ``<artifact_sha256>/<name in the run
    directory>`` for every file of each run's ``replay.json`` ``files``, its
    ``replay.json`` and its ``report.json``, sorted by name, while ``plan_commit``,
    ``plan_path`` and ``plan_sha256`` name the designated plan, ``run_log_commit``,
    ``run_log_path`` and ``run_log_sha256`` the log read and its blob's bytes, and
    ``cost_evidence_sha256`` binds the cost evidence;
    ``tail_levels`` are the two exact fractions of ``familywise_levels(m)`` written
    ``p/q`` in lowest terms; ``tie_break`` lists the tied eligible candidates in
    ``cost_order_key`` order, empty without a tie. With ``familywise.m == 0`` no
    contrast interval is computed, ``tail_levels`` and every ``contrasts`` list are
    empty and nothing beats anything.

    Raises:
        PlanError: ``plan_uncommitted`` for a plan reference that is not a blob,
            ``plan_mismatch`` if a run was made under another designation or its
            observations are not the plan's, or a plan candidate has no run;
            ``run_log_invalid``, ``late_designation`` or ``run_not_logged`` as above;
            ``history_incomplete`` if ``repository`` lacks the complete parent history
            of ``run_log.commit``;
        RunIntegrityError: ``run_invalid`` if a run fails a replay check or its report
            is not the regenerated one; ``cost_evidence_invalid`` if the evidence's SHA-256 is
            not the plan's or a candidate is missing from it.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "ReplayOutcome",
    "compare_runs",
    "replay_run",
    "scoring_code_sha256",
    "select_candidates",
]
