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


def replay_run(bundle_root: Path, run_dir: Path, out: Path) -> ReplayOutcome:
    """Rescores ``run_dir`` and writes ``report.json``, ``report.md`` and ``replay.json``.

    The written files are byte-identical to the run's own. Checks, in order:

    1. ``out`` and ``out.incomplete`` do not exist;
    2. ``replay.json`` is strict JSON and valid; its ``files`` are sorted by name and
       have exactly the roles ``model_card``, ``comparator_card``, three
       ``predictions`` (``PREDICTIONS_FILES``), ``model_inventory`` and
       ``comparator_inventory`` iff that card has an inventory, ``selection_plan`` and
       ``own_recordings`` iff the run had them, and nothing else; each file exists in
       ``run_dir`` with its SHA-256;
    3. cards load from ``inputs/<role>-card.json`` with ``load_model_card(...,
       inventory_path=inputs/<role>-inventory.jsonl)``; card bytes are never rewritten
       and the paths inside a card are not followed;
    4. the bundle's recomputed digests equal ``replay.json``'s ``bundle``;
    5. every archive's header equals the bundle (id, manifest and ledger SHA-256), its
       card (``ModelIdentityRef``), the configuration's ``input_rate``, and the bound
       call and timeout; its rows are exactly the ledger's ``test`` rows with a non-null
       label, none missing and none extra;
    6. the installed numpy and SER versions equal ``observation_code.numpy_version``
       and ``ser_version``, and ``scoring_code_sha256()`` equals ``replay.json``'s: the
       draws of 8.3 depend on numpy's PCG64 stream and the bytes on the scoring code,
       which another checkout at the same SER version may change.

    The report's ``code`` is ``observation_code``, never the replaying process's.

    Raises:
        OutputExistsError: ``out`` or its staging directory exists.
        RunIntegrityError: ``run_invalid`` for any failed check 2, 3 or 5.
        BundleError: The bundle is not the one the run bound (check 4).
        EnvironmentMismatchError: Check 6.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def compare_runs(
    bundle_root: Path,
    run_a: Path,
    run_b: Path,
    basis: Literal["reference", "common"],
    out: Path,
) -> str:
    """Descriptive comparison (10.2): unadjusted 95% intervals of the UAR difference on
    ``K*_d`` (``reference``) or ``K_AB`` (``common``). Writes ``comparison.json``;
    returns its SHA-256.

    Refuses an existing ``out`` or ``out.incomplete`` before reading anything, and
    leaves nothing on failure. Each run then passes ``replay_run``'s checks 2 to 6, and
    its ``report.json`` must equal, byte for byte, the report regenerated from its
    archives (``run_invalid``); the comparison reads the regenerated values only.
    ``files`` bind everything read: for each run, ``a/<name>`` or ``b/<name>`` for every
    file of its ``replay.json`` ``files`` (cards, inventories, plan, own recordings,
    archives), ``replay.json`` and ``report.json``; sorted by name. Datasets and
    languages are in code-point order.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def select_candidates(
    bundle_root: Path,
    plan: Path,
    cost_evidence: Path,
    runs: Sequence[Path],
    out: Path,
) -> str:
    """Confirmatory selection (10.5) over runs whose reports record ``plan``'s SHA-256.

    Writes ``selection.json``; returns its SHA-256. Order of checks: ``out`` and
    ``out.incomplete`` absent; the plan (strict JSON, schema, ``check_plan``); the cost
    evidence (its SHA-256 is the plan's, it lists every candidate once); then for each
    run: ``replay_run``'s checks 2 to 6; its ``inputs/selection-plan.json`` exists and
    its bytes equal ``plan``'s (``plan_mismatch``); its ``report.json`` equals, byte for
    byte, the report regenerated from its archives (``run_invalid``); finally every plan
    candidate has exactly one run. Eligibility, acceptance and the contrasts come from
    the regenerated reports and archives only. Nothing is left on failure.

    The result does not depend on the order of ``runs``: candidates are in code-point
    order of ``artifact_sha256``; ``comparisons`` hold one entry per unordered pair,
    ``a`` the smaller SHA-256, with the contrasts of protocol 10.2 (``Δ = UAR_a −
    UAR_b``) in the plan's language order, a mixed-unit language's datasets in
    code-point order in its place; ``files`` are ``<artifact_sha256>/<name in the run
    directory>`` for every file of each run's ``replay.json`` ``files``, its
    ``replay.json`` and its ``report.json``, sorted by name, while ``plan_sha256`` and
    ``cost_evidence_sha256`` bind the plan and the cost evidence;
    ``tail_levels`` are the two exact fractions of ``familywise_levels(m)`` written
    ``p/q`` in lowest terms; ``tie_break`` lists the tied eligible candidates in
    ``cost_order_key`` order, empty without a tie. With ``familywise.m == 0`` no
    contrast interval is computed, ``tail_levels`` and every ``contrasts`` list are
    empty and nothing beats anything.

    Raises:
        PlanError: ``plan_mismatch`` if a run was scored without this plan, or a plan
            candidate has no run;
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
