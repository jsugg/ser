"""Scoring from archives: ``replay``, ``compare`` and ``select`` never call a model.

A run directory is self-contained besides the bundle: ``inputs/`` holds byte copies of
every card, inventory, plan and status file the run read, ``predictions/`` the archives,
and ``replay.json`` binds them all by SHA-256. Replay re-reads exactly those files.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Literal, cast

import numpy as np

import ser
from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.aggregate import (
    dataset_flags,
    language_interval_block,
    mean_or_none,
    reference_labels,
    required_datasets,
)
from ser._internal.bench.audit import run_audit
from ser._internal.bench.bundle import LoadedBundle, load_bundle, scored_entries
from ser._internal.bench.contracts import (
    BENCHMARK_LANGUAGES,
    INPUTS_DIR,
    NATIVE_FALLBACK_REVISION,
    PREDICTIONS_FILES,
    REPLAY_MANIFEST_FILE,
    REPORT_FILE,
    REPORT_MARKDOWN_FILE,
    SCHEMA_COMPARISON,
    SCHEMA_SELECTION,
    BoundFile,
    CodeVersion,
    ComparedRun,
    Comparison,
    ComparisonDataset,
    ComparisonLanguage,
    Configuration,
    Contrast,
    CostEvidence,
    Interval,
    OwnRecordings,
    PairComparison,
    ReplayManifest,
    Report,
    SchemaId,
    Selection,
    SelectionCandidate,
    SelectionPlan,
)
from ser._internal.bench.decision import (
    RunIdentity,
    beats,
    check_plan,
    check_plan_against_run,
    cost_order_key,
    familywise_levels,
)
from ser._internal.bench.designation import (
    GitRepository,
    PlanRef,
    read_designated_plan,
    source_repository,
)
from ser._internal.bench.errors import (
    AuditFailedError,
    BundleError,
    EnvironmentMismatchError,
    ModelCardError,
    PlanError,
    RunIntegrityError,
)
from ser._internal.bench.files import read_regular_file, staged_output, write_files
from ser._internal.bench.predictions import PredictionsArchive, parse_predictions
from ser._internal.bench.provenance import (
    LoadedModelCard,
    assess_provenance,
    effective_level,
    load_model_card,
)
from ser._internal.bench.render import render_markdown
from ser._internal.bench.report import (
    ScoringInputs,
    archive_model,
    build_report,
    mean_per_resample,
    model_identity,
    percentile_interval,
    serialise_report,
    uar_resamples,
)
from ser._internal.bench.runlog import RunLogLine, is_late, line_of_run, read_run_log
from ser._internal.bench.scoring import scored_labels

_CARDS = {"inputs/comparator-card.json": "comparator_card", "inputs/model-card.json": "model_card"}
_REQUIRED_ROLES = {**_CARDS, **{name: "predictions" for name in PREDICTIONS_FILES.values()}}
_OPTIONAL_ROLES = {
    "inputs/comparator-inventory.jsonl": "comparator_inventory",
    "inputs/model-inventory.jsonl": "model_inventory",
    "inputs/own-recordings.json": "own_recordings",
    "inputs/selection-plan.json": "selection_plan",
}
_PLAN_FILE = f"{INPUTS_DIR}/selection-plan.json"
_OWN_RECORDINGS_FILE = f"{INPUTS_DIR}/own-recordings.json"
_RUN_FILE_ROLES = {REPLAY_MANIFEST_FILE: "replay_manifest", REPORT_FILE: "report"}
_LATE = "late_designation"


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    report_sha256: str


@dataclass(frozen=True, slots=True)
class _Run:
    """A run directory that passed replay checks 2 to 8, and its regenerated report."""

    replay: ReplayManifest
    replay_bytes: bytes
    files: Mapping[str, bytes]
    """Every file ``replay.json`` binds, by name."""
    inputs: ScoringInputs
    plan: SelectionPlan | None
    report: Report
    report_bytes: bytes


def scoring_code_sha256() -> str:
    """Identity of the code that turns archives into report bytes.

    Over every ``.py`` and ``.json`` file of the installed ``ser._internal.bench``
    package, in code-point order of its POSIX path relative to the package directory:
    the line ``<sha256 of its bytes> <path>`` LF; the SHA-256 of the concatenated lines.
    """
    package = Path(__file__).parent
    paths = sorted(
        p.relative_to(package).as_posix()
        for p in package.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json")
    )
    lines = "".join(
        f"{canonical_json.sha256_hex((package / path).read_bytes())} {path}\n" for path in paths
    )
    return canonical_json.sha256_hex(lines.encode())


def _read(run_dir: Path, name: str) -> bytes:
    try:
        return read_regular_file(run_dir, name)
    except BundleError:
        raise RunIntegrityError from None


def _document(data: bytes, schema: SchemaId) -> object:
    """Strict JSON valid against ``schema``; ``ValueError`` otherwise."""
    document = canonical_json.loads_strict(data)
    schemas.validate(schema, document)
    return document


def _replay_manifest(run_dir: Path) -> tuple[ReplayManifest, bytes]:
    data = _read(run_dir, REPLAY_MANIFEST_FILE)
    try:
        return cast(ReplayManifest, _document(data, "ser.bench.replay-manifest/v1")), data
    except ValueError:
        raise RunIntegrityError from None


def _check_environment(replay: ReplayManifest) -> None:
    """Check 8: the draws depend on numpy's stream and the bytes on the scoring code."""
    code = replay["observation_code"]
    if (
        code["numpy_version"] != np.__version__
        or code["ser_version"] != ser.__version__
        or replay["scoring_code_sha256"] != scoring_code_sha256()
    ):
        raise EnvironmentMismatchError


def _bound_files(run_dir: Path, replay: ReplayManifest) -> dict[str, bytes]:
    """Check 2: names sorted and unique, each with its own role and SHA-256."""
    names = [f["name"] for f in replay["files"]]
    if names != sorted(set(names)):
        raise RunIntegrityError
    roles = {f["name"]: f["role"] for f in replay["files"]}
    if any(_REQUIRED_ROLES.get(n, _OPTIONAL_ROLES.get(n)) != role for n, role in roles.items()):
        raise RunIntegrityError
    if not _REQUIRED_ROLES.keys() <= roles.keys():
        raise RunIntegrityError
    if (_PLAN_FILE in roles) != (replay["selection_plan"] is not None):
        raise RunIntegrityError
    files = {}
    for bound in replay["files"]:
        data = _read(run_dir, bound["name"])
        if canonical_json.sha256_hex(data) != bound["sha256"]:
            raise RunIntegrityError
        files[bound["name"]] = data
    return files


def _card(run_dir: Path, files: Mapping[str, bytes], role: str) -> LoadedModelCard:
    """Check 4: the card copy and the inventory copy the run bound, never a card path."""
    name = f"{INPUTS_DIR}/{role}-card.json"
    inventory = f"{INPUTS_DIR}/{role}-inventory.jsonl"
    try:
        document = canonical_json.loads_strict(files[name])
    except ValueError:
        raise RunIntegrityError from None
    provenance = document.get("provenance") if isinstance(document, dict) else None
    has_inventory = isinstance(provenance, dict) and provenance.get("inventory") is not None
    if has_inventory != (inventory in files):
        raise RunIntegrityError
    try:
        card = load_model_card(
            run_dir / name, inventory_path=run_dir / inventory if has_inventory else None
        )
    except ModelCardError:
        raise RunIntegrityError from None
    if card.card_bytes != files[name] or card.inventory_bytes != files.get(inventory):
        raise RunIntegrityError
    return card


def _recorded_rows(card: LoadedModelCard, archive: bytes) -> LoadedModelCard:
    """The card with the ``training_rows_sha256`` its archive header records; the run
    writes one only for a card that claims ``verified`` and has an inventory."""
    recorded = parse_predictions(archive).header["model"].get("training_rows_sha256")
    if recorded is None:
        return card
    if card.card["provenance"]["level"] != "verified" or card.inventory is None:
        raise RunIntegrityError
    return replace(card, artifact_training_rows_sha256=recorded)


def _check_bundle(bundle: LoadedBundle, replay: ReplayManifest) -> None:
    """Check 5: the bundle's recomputed digests are the ones the run bound, and the
    recorded decoder and resampler are the bundle's pins (the platform is not compared)."""
    manifest = bundle.manifest
    recomputed = {
        "id": manifest["bundle_id"],
        "manifest_sha256": bundle.manifest_sha256,
        "rows_sha256": manifest["rows_sha256"],
        "split_ledger_sha256": bundle.split_ledger_sha256,
        "identity_ledger_sha256": bundle.identity_ledger_sha256,
        "dataset_cards": dict(bundle.card_sha256),
    }
    if not schemas.json_equal(dict(replay["bundle"]), recomputed):
        raise BundleError("bundle_invalid", "files", "the bundle is not the one the run bound")
    if not schemas.json_equal(dict(replay["protocol"]), dict(manifest["protocol"])):
        raise RunIntegrityError
    environment = replay["environment"]
    preprocessing = manifest["preprocessing"]
    for codec in ("decoder", "resampler"):
        pinned = {k: preprocessing[codec][k] for k in ("name", "version", "components")}
        if not schemas.json_equal(dict(environment[codec]), pinned):
            raise EnvironmentMismatchError


def _code_accepted(
    configuration: Configuration,
    code: CodeVersion,
    observation: CodeVersion,
    native_fallback_revision: str | None,
) -> bool:
    if schemas.json_equal(dict(code), dict(observation)):
        return True
    return (
        configuration == "fast@native"
        and native_fallback_revision is not None
        and code["commit"] == native_fallback_revision
        and code["clean_tree"] is True
    )


def _archives(
    bundle: LoadedBundle,
    files: Mapping[str, bytes],
    cards: Mapping[str, LoadedModelCard],
    observation: CodeVersion,
    native_fallback_revision: str | None,
) -> dict[Configuration, PredictionsArchive]:
    """Check 6: every archive's header and rows against the bundle, its card and code."""
    manifest = bundle.manifest
    preprocessing = manifest["preprocessing"]
    expected = sorted(
        (e["dataset"], e["sample_id"])
        for d in manifest["datasets"]
        for e in scored_entries(bundle, d["id"])
    )
    archives: dict[Configuration, PredictionsArchive] = {}
    for configuration, name in PREDICTIONS_FILES.items():
        archive = parse_predictions(files[name])
        header = archive.header
        card = cards["model" if configuration == "model" else "comparator"]
        identity = archive_model(card)
        if configuration == "fast@native" and not schemas.json_equal(
            dict(header["code"]), dict(observation)
        ):
            identity = model_identity(card)
        if not (
            header["configuration"] == configuration
            and header["bundle_id"] == manifest["bundle_id"]
            and header["manifest_sha256"] == bundle.manifest_sha256
            and header["split_ledger_sha256"] == bundle.split_ledger_sha256
            and schemas.json_equal(dict(header["model"]), dict(identity))
            and header["input_rate"] == ("native" if configuration == "fast@native" else "16k")
            and schemas.json_equal(dict(header["call"]), dict(preprocessing["call"]))
            and schemas.json_equal(header["timeout_seconds"], preprocessing["timeout_seconds"])
            and _code_accepted(configuration, header["code"], observation, native_fallback_revision)
            and [(row["dataset"], row["sample_id"]) for row in archive.rows] == expected
        ):
            raise RunIntegrityError
        archives[configuration] = archive
    return archives


def _required(
    bundle: LoadedBundle, source_in_training: frozenset[str]
) -> dict[str, tuple[str, ...]]:
    flags = dataset_flags(bundle, source_in_training)
    return {
        language: required_datasets(bundle, language, flags) for language in BENCHMARK_LANGUAGES
    }


def _load_run(
    bundle_root: Path,
    run_dir: Path,
    repository: GitRepository | None,
    native_fallback_revision: str | None,
) -> _Run:
    """Checks 2 to 8 of ``replay_run`` (8 right after ``replay.json`` is read), then the
    report regenerated from the verified files."""
    replay, replay_bytes = _replay_manifest(run_dir)
    _check_environment(replay)
    files = _bound_files(run_dir, replay)
    observation = replay["observation_code"]

    designation = replay["selection_plan"]
    if designation is not None:
        source = source_repository() if repository is None else repository
        held = read_designated_plan(
            source,
            PlanRef(designation["commit"], designation["path"]),
            observation["commit"],
            observation["clean_tree"],
        )
        if held != files[_PLAN_FILE]:
            raise PlanError("plan_uncommitted")

    cards = {role: _card(run_dir, files, role) for role in ("model", "comparator")}
    cards["model"] = _recorded_rows(cards["model"], files[PREDICTIONS_FILES["model"]])
    cards["comparator"] = _recorded_rows(cards["comparator"], files[PREDICTIONS_FILES["fast@16k"]])
    bundle = load_bundle(bundle_root)
    _check_bundle(bundle, replay)
    archives = _archives(bundle, files, cards, observation, native_fallback_revision)

    model, comparator = cards["model"], cards["comparator"]
    model_assessment = assess_provenance(model, bundle)
    audit = run_audit(bundle, model_assessment)
    if not audit.passed:
        raise AuditFailedError(audit)

    plan: SelectionPlan | None = None
    if designation is not None:
        try:
            plan = cast(SelectionPlan, _document(files[_PLAN_FILE], "ser.bench.selection-plan/v1"))
        except ValueError:
            raise PlanError("plan_invalid") from None
        required = _required(bundle, audit.source_in_training)
        mixed = frozenset(
            language
            for language, datasets in required.items()
            if "ci_mixed_units" in language_interval_block(bundle, datasets)
        )
        header = archives["model"].header
        check_plan_against_run(
            plan,
            RunIdentity(
                protocol_document_sha256=bundle.manifest["protocol"]["document_sha256"],
                bundle_id=bundle.manifest["bundle_id"],
                manifest_sha256=bundle.manifest_sha256,
                split_ledger_sha256=bundle.split_ledger_sha256,
                model_artifact_sha256=model.card["artifact"]["sha256"],
                model_card_sha256=model.card_sha256,
                model_label_set_id=model.card["label_set"]["id"],
                model_provenance=effective_level(model, bundle),
                comparator_artifact_sha256=comparator.card["artifact"]["sha256"],
                comparator_card_sha256=comparator.card_sha256,
                call=header["call"],
                timeout_seconds=header["timeout_seconds"],
                code=observation,
                required_datasets=required,
                reference_labels={
                    d: reference_labels(bundle, d) for ds in required.values() for d in ds
                },
                mixed_units=mixed,
            ),
        )

    own: OwnRecordings | None = None
    if _OWN_RECORDINGS_FILE in files:
        try:
            own = cast(
                OwnRecordings,
                _document(files[_OWN_RECORDINGS_FILE], "ser.bench.own-recordings/v1"),
            )
        except ValueError:
            raise RunIntegrityError from None

    inputs = ScoringInputs(
        bundle=bundle,
        audit=audit,
        model=model,
        model_assessment=model_assessment,
        comparator=comparator,
        comparator_assessment=assess_provenance(comparator, bundle),
        archives=archives,
        archive_sha256={
            c: canonical_json.sha256_hex(files[name]) for c, name in PREDICTIONS_FILES.items()
        },
        selection_plan=plan,
        selection_plan_sha256=(
            None if plan is None else canonical_json.sha256_hex(files[_PLAN_FILE])
        ),
        selection_plan_ref=designation,
        own_recordings=own,
        own_recordings_sha256=(
            None if own is None else canonical_json.sha256_hex(files[_OWN_RECORDINGS_FILE])
        ),
        code=observation,
    )
    report = build_report(inputs, canonical_json.sha256_hex(replay_bytes))
    return _Run(replay, replay_bytes, files, inputs, plan, report, serialise_report(report))


def replay_run(
    bundle_root: Path,
    run_dir: Path,
    out: Path,
    *,
    repository: GitRepository | None = None,
    native_fallback_revision: str | None = NATIVE_FALLBACK_REVISION,
) -> ReplayOutcome:
    """Rescores ``run_dir`` and writes ``report.json``, ``report.md`` and ``replay.json``.

    The written files are byte-identical to the run's own: ``replay.json`` is the run's
    verified bytes. ``repository`` is where a plan is verified
    (``designation.source_repository()`` when ``None``; read only for a run with a
    plan). ``native_fallback_revision`` is the only commit a ``fast@native`` archive
    may come from besides ``observation_code`` (``NATIVE_FALLBACK_REVISION``). Checks, in
    order (check 8 runs right after ``replay.json`` is read, so that another numpy, SER
    or scoring code is reported as such, not as an archive that disagrees with it):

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
    5. the bundle's recomputed digests equal ``replay.json``'s ``bundle``, and its
       ``environment`` decoder and resampler equal the bundle's pins (name, version,
       components; ``environment_mismatch``); ``platform`` is recorded, never compared;
    6. every archive's header equals the bundle (id, manifest and ledger SHA-256), its
       card (``ModelIdentityRef``), the configuration's ``input_rate``, and the bound
       call and timeout; its ``code`` equals ``observation_code``, except that a
       ``fast@native`` header may instead have ``code.commit`` equal to
       ``native_fallback_revision`` (when that is not ``None``) with ``clean_tree``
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
        EnvironmentMismatchError: Check 8, or a recorded codec other than the pin (check 5).
        AuditFailedError: The bundle fails the leakage audit (protocol 6), checked
            after check 6 and before any score.
    """
    with staged_output(out) as staging:
        run = _load_run(bundle_root, run_dir, repository, native_fallback_revision)
        markdown = render_markdown(json.loads(run.report_bytes))
        write_files(
            staging,
            {
                REPLAY_MANIFEST_FILE: run.replay_bytes,
                REPORT_FILE: run.report_bytes,
                REPORT_MARKDOWN_FILE: markdown.encode("utf-8"),
            },
        )
    return ReplayOutcome(canonical_json.sha256_hex(run.report_bytes))


def _admit(
    bundle_root: Path,
    run_dir: Path,
    repository: GitRepository,
    native_fallback_revision: str | None,
    lines: Sequence[RunLogLine],
) -> _Run:
    """A run of ``compare`` or ``select``: replay checks 2 to 8, its log line, and its
    ``report.json`` equal to the regenerated one."""
    run = _load_run(bundle_root, run_dir, repository, native_fallback_revision)
    line = line_of_run(run.replay, run.inputs.model, run.inputs.comparator)
    if line is None or line not in lines:
        raise PlanError("run_not_logged")
    if _read(run_dir, REPORT_FILE) != run.report_bytes:
        raise RunIntegrityError
    return run


def _bound(prefix: str, run: _Run) -> list[BoundFile]:
    """Every file of ``run`` a comparison or selection read, named ``<prefix>/<name>``."""
    roles = {f["name"]: f["role"] for f in run.replay["files"]}
    named = {name: (roles[name], data) for name, data in run.files.items()}
    named[REPLAY_MANIFEST_FILE] = (_RUN_FILE_ROLES[REPLAY_MANIFEST_FILE], run.replay_bytes)
    named[REPORT_FILE] = (_RUN_FILE_ROLES[REPORT_FILE], run.report_bytes)
    return [
        {"name": f"{prefix}/{name}", "role": role, "sha256": canonical_json.sha256_hex(data)}
        for name, (role, data) in named.items()
    ]


type _Uar = tuple[Fraction | None, tuple[Fraction | None, ...] | None]


def _model_uar(run: _Run, dataset: str, scored: Sequence[str]) -> _Uar:
    inputs = run.inputs
    labels = inputs.model.card["label_set"]["labels"]
    return uar_resamples(inputs.bundle, dataset, inputs.archives["model"], labels, scored)


def _delta(a: _Uar, b: _Uar) -> _Uar:
    """``Δ = UAR_a − UAR_b``, on the point values and on each resample."""
    point = None if a[0] is None or b[0] is None else a[0] - b[0]
    if point is None or a[1] is None or b[1] is None:
        return point, None
    values = tuple(
        None if x is None or y is None else x - y for x, y in zip(a[1], b[1], strict=True)
    )
    return point, values


def _language_delta(deltas: Sequence[_Uar]) -> _Uar:
    point = mean_or_none([d[0] for d in deltas])
    columns = [d[1] for d in deltas]
    if point is None or any(c is None for c in columns):
        return point, None
    return point, mean_per_resample(cast(list[tuple[Fraction | None, ...]], columns))


def _interval(
    delta: _Uar, levels: tuple[Fraction, Fraction] | None = None
) -> tuple[Fraction, Fraction] | None:
    if delta[1] is None:
        return None
    if levels is None:
        return percentile_interval(delta[1])
    return percentile_interval(delta[1], levels)


def _text(bounds: tuple[Fraction, Fraction] | None) -> Interval | None:
    if bounds is None:
        return None
    return {
        "lower": canonical_json.format_decimal(bounds[0]),
        "upper": canonical_json.format_decimal(bounds[1]),
    }


def _decimal(value: Fraction | None) -> str | None:
    return None if value is None else canonical_json.format_decimal(value)


def _compared(run: _Run) -> ComparedRun:
    model = run.inputs.model
    return {
        "artifact_sha256": model.card["artifact"]["sha256"],
        "card_sha256": model.card_sha256,
        "report_sha256": canonical_json.sha256_hex(run.report_bytes),
        "predictions_sha256": run.inputs.archive_sha256["model"],
    }


def compare_runs(
    bundle_root: Path,
    run_a: Path,
    run_b: Path,
    basis: Literal["reference", "common"],
    out: Path,
    *,
    run_log: PlanRef,
    repository: GitRepository | None = None,
    native_fallback_revision: str | None = NATIVE_FALLBACK_REVISION,
) -> str:
    """Descriptive comparison (10.2): unadjusted 95% intervals of the UAR difference on
    ``K*_d`` (``reference``) or ``K_AB`` (``common``). Writes ``comparison.json``;
    returns its SHA-256.

    Refuses an existing ``out`` or ``out.incomplete`` before reading anything, and
    leaves nothing on failure. Then ``runlog.read_run_log(repository, run_log)``
    (``run_log_invalid``; ``history_incomplete`` without complete parent history). Each
    run then passes ``replay_run``'s checks 2 to 8 and its audit, its ``runlog.line_of_run`` is a line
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

    Every scored dataset of the bundle is compared; a language's ``cohort`` is ``D_ℓ``,
    and its ``ci_mixed_units`` or ``ci_unavailable_shared_groups`` nulls its interval.
    An entry's flags also hold ``ci_undefined`` when its difference exists and its
    interval does not. ``plan_sha256`` is the SHA-256 of the plan both runs were made
    under, ``null`` unless both name the same plan bytes. A ``files`` role is the one
    ``replay.json`` gives, ``replay_manifest`` or ``report``.
    """
    with staged_output(out) as staging:
        source = source_repository() if repository is None else repository
        lines = read_run_log(source, run_log)
        log_bytes = source.blob(run_log.commit, run_log.path) or b""
        runs = [
            _admit(bundle_root, path, source, native_fallback_revision, lines)
            for path in (run_a, run_b)
        ]
        first, second = runs
        if first.replay["attempt"] == second.replay["attempt"]:
            raise PlanError("run_not_logged")
        late = any(
            run.plan is not None
            and run.replay["selection_plan"] is not None
            and is_late(
                source,
                run_log,
                lines,
                PlanRef(
                    run.replay["selection_plan"]["commit"], run.replay["selection_plan"]["path"]
                ),
                run.plan,
            )
            for run in runs
        )
        bundle = first.inputs.bundle
        manifest = bundle.manifest
        common = set(first.inputs.model.card["label_set"]["labels"]).intersection(
            second.inputs.model.card["label_set"]["labels"]
        )
        deltas: dict[str, _Uar] = {}
        datasets: list[ComparisonDataset] = []
        for entry in sorted(manifest["datasets"], key=lambda item: item["id"]):
            if entry["role"] == "training_only":
                continue
            d = entry["id"]
            if basis == "reference":
                labels = reference_labels(bundle, d)
            else:
                test = (cast(str, e["label"]) for e in scored_entries(bundle, d))
                dataset_labels = manifest["label_sets"][cast(str, entry["label_set_id"])]
                labels = scored_labels(dataset_labels, sorted(common), test)
            delta = _delta(_model_uar(first, d, labels), _model_uar(second, d, labels))
            deltas[d] = delta
            bounds = _interval(delta)
            flags = ["ci_undefined"] if delta[0] is not None and bounds is None else []
            datasets.append(
                {
                    "dataset": d,
                    "scored_labels": list(labels),
                    "delta_uar": _decimal(delta[0]),
                    "interval": _text(bounds),
                    "flags": sorted(flags + ([_LATE] if late else [])),
                }
            )
        languages: list[ComparisonLanguage] = []
        for language, cohort in _required(bundle, first.inputs.audit.source_in_training).items():
            block = language_interval_block(bundle, cohort) if cohort else ()
            delta = _language_delta([deltas[d] for d in cohort])
            bounds = None if block else _interval(delta)
            language_flags: list[str] = list(block)
            if delta[0] is not None and not block and bounds is None:
                language_flags.append("ci_undefined")
            languages.append(
                {
                    "language": language,
                    "cohort": list(cohort),
                    "delta_uar": _decimal(delta[0]),
                    "interval": _text(bounds),
                    "flags": sorted(language_flags + ([_LATE] if late else [])),
                }
            )
        plan_digests = {
            canonical_json.sha256_hex(run.files[_PLAN_FILE]) if _PLAN_FILE in run.files else None
            for run in runs
        }
        comparison: Comparison = {
            "schema": SCHEMA_COMPARISON,
            "descriptive": True,
            "basis": basis,
            "a": _compared(first),
            "b": _compared(second),
            "plan_sha256": next(iter(plan_digests)) if len(plan_digests) == 1 else None,
            "run_log_commit": run_log.commit,
            "run_log_path": run_log.path,
            "run_log_sha256": canonical_json.sha256_hex(log_bytes),
            "files": sorted(_bound("a", first) + _bound("b", second), key=lambda f: f["name"]),
            "datasets": datasets,
            "languages": languages,
        }
        data = canonical_json.dumps_document(comparison)
        write_files(staging, {"comparison.json": data})
    return canonical_json.sha256_hex(data)


def _plan_at(repository: GitRepository, plan: PlanRef) -> tuple[SelectionPlan, bytes]:
    data = repository.blob(plan.commit, plan.path)
    if data is None:
        raise PlanError("plan_uncommitted")
    try:
        document = cast(SelectionPlan, _document(data, "ser.bench.selection-plan/v1"))
    except ValueError:
        raise PlanError("plan_invalid") from None
    check_plan(document)
    return document, data


def _cost_evidence(path: Path, plan: SelectionPlan) -> tuple[CostEvidence, bytes]:
    try:
        data = path.read_bytes()
    except OSError:
        raise PlanError("cost_evidence_invalid") from None
    if canonical_json.sha256_hex(data) != plan["cost_evidence_sha256"]:
        raise PlanError("cost_evidence_invalid")
    try:
        evidence = cast(CostEvidence, _document(data, "ser.bench.cost-evidence/v1"))
    except ValueError:
        raise PlanError("cost_evidence_invalid") from None
    listed = Counter(c["artifact_sha256"] for c in evidence["candidates"])
    if any(listed[c["artifact_sha256"]] != 1 for c in plan["candidates"]):
        raise PlanError("cost_evidence_invalid")
    return evidence, data


def _designated(run_dir: Path, plan: PlanRef, plan_bytes: bytes) -> None:
    """Before any value of a run is read: it was made under exactly ``plan``."""
    replay, _ = _replay_manifest(run_dir)
    if replay["selection_plan"] != {"commit": plan.commit, "path": plan.path}:
        raise PlanError("plan_mismatch")
    try:
        held = read_regular_file(run_dir, _PLAN_FILE)
    except BundleError:
        raise PlanError("plan_mismatch") from None
    if held != plan_bytes:
        raise PlanError("plan_mismatch")


type _Reason = Literal["label_set", "provenance", "model_flags", "acceptance", "missing_run"]


def _ineligible(report: Report) -> list[_Reason]:
    acceptance = report["acceptance"]
    reasons: list[_Reason] = []
    if not acceptance["label_set_is_reference"]:
        reasons.append("label_set")
    if report["model"]["provenance"] not in ("verified", "declared"):
        reasons.append("provenance")
    if any(language["model_flags_on_required"] for language in acceptance["languages"]):
        reasons.append("model_flags")
    if not acceptance["accepted"]:
        reasons.append("acceptance")
    return sorted(reasons)


def _fraction(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def select_candidates(
    bundle_root: Path,
    plan: PlanRef,
    cost_evidence: Path,
    runs: Sequence[Path],
    out: Path,
    *,
    run_log: PlanRef,
    repository: GitRepository | None = None,
    native_fallback_revision: str | None = NATIVE_FALLBACK_REVISION,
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
    ``replay_run``'s checks 2 to 8 and its audit, so the observation identities of the model and of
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

    A candidate is ineligible (``ineligible_because``, in code-point order) for
    ``label_set`` (``acceptance.label_set_is_reference`` false), ``provenance`` (not
    ``verified`` or ``declared``), ``model_flags`` (a language's
    ``model_flags_on_required`` is not empty) or ``acceptance`` (not ``accepted``);
    ``wins`` counts the eligible candidates it beats, 0 for an ineligible one. A
    language contrast whose ``D_ℓ`` is empty or holds shared speaker groups (8.4) is
    null. A pair with a candidate ineligible for ``model_flags`` keeps its contrasts with
    null bounds and nobody beats anybody: a flagged result never enters 10.2 (protocol
    1); ``familywise.m`` and ``tail_levels`` stay the plan's. ``b`` beats ``a`` on the negated contrasts.

    Raises:
        PlanError: ``plan_uncommitted`` for a plan reference that is not a blob,
            ``plan_mismatch`` if a run was made under another designation or its
            observations are not the plan's, or a plan candidate has no run;
            ``run_log_invalid``, ``late_designation`` or ``run_not_logged`` as above;
            ``history_incomplete`` if ``repository`` lacks the complete parent history
            of ``run_log.commit``; ``cost_evidence_invalid`` if the evidence's SHA-256
            is not the plan's or a candidate is missing from it.
        RunIntegrityError: ``run_invalid`` if a run fails a replay check or its report
            is not the regenerated one.
    """
    with staged_output(out) as staging:
        source = source_repository() if repository is None else repository
        designated, plan_bytes = _plan_at(source, plan)
        evidence, evidence_bytes = _cost_evidence(cost_evidence, designated)
        for run_dir in runs:
            _designated(run_dir, plan, plan_bytes)
        lines = read_run_log(source, run_log)
        if is_late(source, run_log, lines, plan, designated):
            raise PlanError("late_designation")
        log_bytes = source.blob(run_log.commit, run_log.path) or b""
        admitted = [
            (run_dir, _admit(bundle_root, run_dir, source, native_fallback_revision, lines))
            for run_dir in runs
        ]
        attempts = Counter(run.replay["attempt"] for _, run in admitted)
        if any(count > 1 for count in attempts.values()):
            raise PlanError("run_not_logged")
        by_candidate: dict[str, tuple[Path, _Run]] = {}
        for run_dir, run in admitted:
            sha = run.inputs.model.card["artifact"]["sha256"]
            if sha in by_candidate:
                raise PlanError("plan_mismatch")
            by_candidate[sha] = (run_dir, run)
        shas = [c["artifact_sha256"] for c in designated["candidates"]]
        if sorted(by_candidate) != shas:
            raise PlanError("plan_mismatch")

        m = designated["familywise"]["m"]
        levels = familywise_levels(m) if m >= 1 else None
        bundle = admitted[0][1].inputs.bundle
        uar: dict[str, dict[str, _Uar]] = {
            sha: {
                d: _model_uar(by_candidate[sha][1], d, labels)
                for entry in designated["languages"]
                for d, labels in entry["scored_labels"].items()
            }
            for sha in shas
        }
        comparisons: list[PairComparison] = []
        beaten: dict[str, set[str]] = {sha: set() for sha in shas}
        reasons = {sha: _ineligible(by_candidate[sha][1].report) for sha in shas}
        for a, b in combinations(shas, 2):
            contrasts: list[Contrast] = []
            bounds: list[tuple[Fraction, Fraction] | None] = []
            flagged = "model_flags" in reasons[a] or "model_flags" in reasons[b]
            if levels is not None:
                for entry in designated["languages"]:
                    cohort = entry["required_datasets"]
                    block = language_interval_block(bundle, cohort) if cohort else ()
                    deltas = {d: _delta(uar[a][d], uar[b][d]) for d in cohort}
                    if "ci_mixed_units" in block:
                        for d in sorted(cohort):
                            bounds.append(None if flagged else _interval(deltas[d], levels))
                            contrasts.append(_contrast("dataset", d, bounds[-1]))
                    else:
                        shared = flagged or bool(block) or not cohort
                        language = (
                            None
                            if shared
                            else _interval(_language_delta(list(deltas.values())), levels)
                        )
                        bounds.append(language)
                        contrasts.append(_contrast("language", entry["language"], language))
            negated = [None if x is None else (-x[1], -x[0]) for x in bounds]
            a_beats_b = bool(bounds) and beats(bounds)
            b_beats_a = bool(negated) and beats(negated)
            if a_beats_b:
                beaten[a].add(b)
            if b_beats_a:
                beaten[b].add(a)
            comparisons.append(
                {
                    "a": a,
                    "b": b,
                    "contrasts": contrasts,
                    "a_beats_b": a_beats_b,
                    "b_beats_a": b_beats_a,
                }
            )

        eligible = [sha for sha in shas if not reasons[sha]]
        wins = {sha: len(beaten[sha] & set(eligible)) if sha in eligible else 0 for sha in shas}
        costs = {c["artifact_sha256"]: c for c in evidence["candidates"]}
        selected = None
        tie_break: list[str] = []
        if eligible:
            best = max(wins[sha] for sha in eligible)
            tied = sorted(
                (sha for sha in eligible if wins[sha] == best),
                key=lambda sha: cost_order_key(costs[sha]),
            )
            selected = tied[0]
            tie_break = tied if len(tied) > 1 else []
        candidates: list[SelectionCandidate] = [
            {
                "artifact_sha256": sha,
                "report_sha256": canonical_json.sha256_hex(by_candidate[sha][1].report_bytes),
                "predictions_sha256": by_candidate[sha][1].inputs.archive_sha256["model"],
                "eligible": not reasons[sha],
                "ineligible_because": reasons[sha],
                "wins": wins[sha],
            }
            for sha in shas
        ]
        selection: Selection = {
            "schema": SCHEMA_SELECTION,
            "plan_commit": plan.commit,
            "plan_path": plan.path,
            "plan_sha256": canonical_json.sha256_hex(plan_bytes),
            "run_log_commit": run_log.commit,
            "run_log_path": run_log.path,
            "run_log_sha256": canonical_json.sha256_hex(log_bytes),
            "cost_evidence_sha256": canonical_json.sha256_hex(evidence_bytes),
            "files": sorted(
                (f for sha in shas for f in _bound(sha, by_candidate[sha][1])),
                key=lambda f: f["name"],
            ),
            "tail_levels": [] if levels is None else [_fraction(q) for q in levels],
            "candidates": candidates,
            "comparisons": comparisons,
            "selected": selected,
            "tie_break": tie_break,
        }
        data = canonical_json.dumps_document(selection)
        write_files(staging, {"selection.json": data})
    return canonical_json.sha256_hex(data)


def _contrast(
    basis: Literal["language", "dataset"], identifier: str, bounds: tuple[Fraction, Fraction] | None
) -> Contrast:
    return {
        "basis": basis,
        "id": identifier,
        "lower": None if bounds is None else canonical_json.format_decimal(bounds[0]),
        "upper": None if bounds is None else canonical_json.format_decimal(bounds[1]),
    }


__all__ = [
    "ReplayOutcome",
    "compare_runs",
    "replay_run",
    "scoring_code_sha256",
    "select_candidates",
]
