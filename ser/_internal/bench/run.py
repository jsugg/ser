"""``ser bench run``: audit, observe three configurations, score, write a run directory."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import stat
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

import ser
from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.aggregate import language_interval_block, reference_labels
from ser._internal.bench.audit import AuditResult, run_audit
from ser._internal.bench.bundle import (
    LoadedBundle,
    audio_bytes,
    load_bundle,
    row_for,
    scored_entries,
    verify_scored_audio,
)
from ser._internal.bench.contracts import (
    CONFIGURATIONS,
    INPUTS_DIR,
    NATIVE_FALLBACK_REVISION,
    NATIVE_PROBE_AMPLITUDE,
    NATIVE_PROBE_FREQUENCY_HZ,
    NATIVE_PROBE_SECONDS,
    PREDICTIONS_FILES,
    REFERENCE_LABEL_SET_ID,
    REFERENCE_LABELS,
    REPLAY_MANIFEST_FILE,
    REPORT_FILE,
    REPORT_MARKDOWN_FILE,
    SCHEMA_PREDICTIONS,
    TARGET_SAMPLE_RATE_HZ,
    CallOptions,
    CodeVersion,
    Configuration,
    OwnRecordings,
    PredictionRow,
    PredictionsHeader,
    SchemaId,
    SelectionPlan,
    SplitLedgerEntry,
)
from ser._internal.bench.decision import RunIdentity, check_plan, check_plan_against_run
from ser._internal.bench.designation import (
    GitRepository,
    PlanRef,
    _run_git,
    read_designated_plan,
    source_package_directory,
    source_repository,
)
from ser._internal.bench.errors import (
    AudioIdentityError,
    BenchError,
    BenchUsageError,
    EnvironmentMismatchError,
    ModelCardError,
    PlanError,
    RunIntegrityError,
)
from ser._internal.bench.files import staged_output, write_files
from ser._internal.bench.observe import (
    Observer,
    bind_training_rows,
    inspect_fast_model,
    open_observer,
)
from ser._internal.bench.predictions import (
    PredictionsArchive,
    parse_predictions,
    serialise_predictions,
)
from ser._internal.bench.preprocess import (
    DecodedAudio,
    check_environment,
    decode_mono,
    pcm16k_sha256,
    resample_16k,
)
from ser._internal.bench.provenance import (
    LoadedModelCard,
    ProvenanceAssessment,
    assess_provenance,
    check_against_bundle,
    derive_comparator_card,
    effective_level,
    load_model_card,
)
from ser._internal.bench.render import render_markdown
from ser._internal.bench.replay import _load_run, _required, scoring_code_sha256
from ser._internal.bench.report import (
    ScoringInputs,
    archive_model,
    build_replay_manifest,
    model_identity,
)
from ser.config import AppConfig, FeatureFlags, reload_settings

type ObserverFactory = Callable[
    [LoadedModelCard, CallOptions, AppConfig], AbstractContextManager[Observer]
]
type ComparatorResolver = Callable[[AppConfig], LoadedModelCard]
"""Returns the default comparator card when ``--comparator`` is absent."""


@dataclass(frozen=True, slots=True)
class RunRequest:
    bundle: Path
    model: Path
    comparator: Path | None
    """``None``: the installed ``fast`` model, resolved by ``ComparatorResolver``."""
    out: Path
    selection_plan: PlanRef | None
    """``--selection-plan P:p``: the designated plan commit and path (decision 10)."""
    own_recordings: Path | None
    native_archive: Path | None = None
    """``--native-archive``: the ``fast@native`` archive of the protocol 9 fallback."""
    attempt: str | None = None
    """``--attempt``: exactly the 32 lowercase hexadecimal digits of the attempt's log
    line, nothing after them (decision 10), recorded as ``replay.json``'s ``attempt``."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    audit: AuditResult
    report_sha256: str | None
    """``None`` when the audit failed and nothing was observed."""
    model_inventory_rows: int = 0
    comparator_inventory_rows: int = 0


LEGACY_FAST_ARTIFACT_SHA256: Final = (
    "90f925f16d33e6d6187de42ca3a00b296fac57089b6d74a845fe7a3fea2268a0"
)
"""The one legacy ``fast`` artifact ``default_comparator`` accepts (O-3): the pickle
trained on RAVDESS alone, the only one of which ``legacy_fast_named`` is true. An
explicit ``--comparator`` card states its own ``named``."""


_OBJECT_ID = re.compile(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})\n")


def _source_state(package: Path) -> tuple[str | None, bool]:
    tracked = _run_git(package, "ls-files", "--error-unmatch", "--", "__init__.py")
    if tracked.returncode != 0 or tracked.stdout != b"__init__.py\n":
        return None, False
    head = _run_git(package, "rev-parse", "--verify", "--quiet", "HEAD")
    if head.returncode != 0 or _OBJECT_ID.fullmatch(head.stdout) is None:
        return None, False
    return os.fsdecode(head.stdout).strip(), _tree_is_clean(package)


def _tree_is_clean(package: Path) -> bool:
    """No change to tracked content and no untracked file, whatever the local Git setup.

    Command-line options override ``status.showUntrackedFiles``, the submodule ignore
    settings and the untracked cache; untracked files are listed against the committed
    ``.gitignore`` files only, never ``core.excludesFile``, ``info/exclude`` or a
    ``.gitignore`` that differs from HEAD's; and an entry marked assume-unchanged or
    skip-worktree, which ``status`` does not compare, counts as a change.
    """
    status = _run_git(
        package, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none"
    )
    untracked = _run_git(
        package, "ls-files", "--others", "--exclude-per-directory=.gitignore", "-z", "--", ":/"
    )
    flags = _run_git(package, "ls-files", "-v", "-z", "--", ":/")
    return (
        _package_matches_head(package)
        and _ignore_rules_are_committed(package)
        and status.returncode == untracked.returncode == flags.returncode == 0
        and status.stdout == b""
        and untracked.stdout == b""
        and not any(entry[:1].islower() or entry[:1] == b"S" for entry in flags.stdout.split(b"\0"))
    )


_IGNORE_FILES: Final = ":(top,glob)**/.gitignore"


def _object_format(package: Path) -> str | None:
    object_format = _run_git(package, "rev-parse", "--show-object-format")
    return {b"sha1\n": "sha1", b"sha256\n": "sha256"}.get(object_format.stdout)


def _ignore_rules_are_committed(package: Path) -> bool:
    """Every rule the untracked listing obeys comes from a ``.gitignore`` HEAD records.

    The listing reads the working ``.gitignore`` files, so an edited one, or an untracked
    one a rule hides, would hide files. Each tracked one must be its index blob, read raw;
    an untracked one may sit only in a directory a tracked rule ignores, which the listing
    never enters. A rule that ignores the file alone leaves its directory read.
    """
    algorithm = _object_format(package)
    top = _run_git(package, "rev-parse", "--show-toplevel")
    tracked = _run_git(package, "ls-files", "--stage", "-z", "--full-name", "--", _IGNORE_FILES)
    hidden = _run_git(
        package,
        *("ls-files", "--others", "--ignored", "--exclude-per-directory=.gitignore"),
        *("-z", "--full-name", "--", _IGNORE_FILES),
    )
    if algorithm is None or top.returncode or tracked.returncode or hidden.returncode:
        return False
    root = Path(os.fsdecode(top.stdout.removesuffix(b"\n")))
    entries = tracked.stdout.split(b"\0")[:-1]
    if not all(_entry_matches(root, entry, algorithm) for entry in entries):
        return False
    directories = {os.path.dirname(path) for path in hidden.stdout.split(b"\0")[:-1]}
    if not directories:
        return True
    if b"" in directories:
        return False
    # "./" keeps a name that starts with ":" from being read as pathspec magic, and
    # --no-index a tracked file below the directory from silencing the rule.
    # Fields per directory: the rule's file (from the top), its line, the rule, the path.
    reasons = _run_git(
        root,
        *("check-ignore", "--no-index", "-v", "-z", "--stdin"),
        stdin=b"".join(b"./" + directory + b"\0" for directory in sorted(directories)),
    )
    fields = reasons.stdout.split(b"\0")[:-1]
    committed = {entry.partition(b"\t")[2] for entry in entries}
    return (
        reasons.returncode == 0
        and len(fields) == 4 * len(directories)
        and committed.issuperset(fields[0::4])
        and not any(rule.startswith(b"!") for rule in fields[2::4])
    )


def _package_matches_head(package: Path) -> bool:
    """Every tracked file of the package, read raw, is the blob HEAD records.

    Git's own comparison runs clean filters and end-of-line conversion, so an edited
    module can compare equal; here the index must equal HEAD and each working file's
    unfiltered bytes must hash to its index entry, with the same type and executable bit.
    """
    algorithm = _object_format(package)
    staged = _run_git(
        package, "diff-index", "--cached", "--quiet", "--ignore-submodules=none", "HEAD", "--", "."
    )
    listing = _run_git(package, "ls-files", "--stage", "-z", "--", ".")
    if algorithm is None or staged.returncode != 0 or listing.returncode != 0:
        return False
    entries = listing.stdout.split(b"\0")[:-1]
    return bool(entries) and all(_entry_matches(package, entry, algorithm) for entry in entries)


def _entry_matches(package: Path, entry: bytes, algorithm: str) -> bool:
    meta, _, name = entry.partition(b"\t")
    mode, object_id, stage = meta.split(b" ")
    path = package / os.fsdecode(name)
    try:
        info = os.lstat(path)
        if mode in (b"100644", b"100755"):
            executable = bool(info.st_mode & stat.S_IXUSR)
            if not stat.S_ISREG(info.st_mode) or executable != (mode == b"100755"):
                return False
            data = path.read_bytes()
        elif mode == b"120000" and stat.S_ISLNK(info.st_mode):
            data = os.fsencode(os.readlink(path))
        else:
            return False
    except OSError:
        return False
    blob = hashlib.new(algorithm, b"blob %d\0" % len(data) + data).hexdigest()
    return stage == b"0" and blob.encode() == object_id


def code_version() -> CodeVersion:
    """Commit and clean-tree state of the SER source if it is a git checkout, else
    ``commit: null, clean_tree: false``; SER, numpy and Python versions.

    The source is a checkout only when its repository tracks the package: an installed
    copy inside some other repository has no commit. Clean means ``git status`` lists
    nothing, untracked files included."""
    try:
        commit, clean = _source_state(source_package_directory())
    except FileNotFoundError:
        commit, clean = None, False
    return {
        "commit": commit,
        "clean_tree": clean,
        "ser_version": ser.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }


def default_comparator(settings: AppConfig) -> LoadedModelCard:
    """The installed ``fast`` model, located with ``settings`` as ``load`` would.

    Its card comes from ``provenance.derive_comparator_card``: the artifact's own
    manifest, the legacy pin of decision 3 and provenance ``unknown``.

    Raises:
        ModelCardError: ``comparator_invalid`` if no ``fast`` model is installed or its
            manifest breaks the legacy pin, or it is not ``LEGACY_FAST_ARTIFACT_SHA256``.
    """
    manifest, path = inspect_fast_model(settings, LEGACY_FAST_ARTIFACT_SHA256)
    card = derive_comparator_card(manifest, path, {REFERENCE_LABEL_SET_ID: list(REFERENCE_LABELS)})
    if card["artifact"]["sha256"] != LEGACY_FAST_ARTIFACT_SHA256:
        raise ModelCardError("comparator_invalid")
    card_bytes = canonical_json.dumps_document(card)
    return LoadedModelCard(
        card=card,
        card_bytes=card_bytes,
        card_sha256=hashlib.sha256(card_bytes).hexdigest(),
        artifact_path=path,
        inventory=None,
        inventory_bytes=None,
        inventory_sha256=None,
    )


NATIVE_PROBE_MAX_RATE_HZ: Final = 384_000
# Allocation limit, about 12 bytes per Hz before any deadline; 384 kHz is the top common PCM rate.


def _probe_tone(rate_hz: int) -> NDArray[np.float32]:
    n = np.arange(NATIVE_PROBE_SECONDS * rate_hz, dtype=np.float64)
    tone = NATIVE_PROBE_AMPLITUDE * np.sin(2 * np.pi * NATIVE_PROBE_FREQUENCY_HZ * n / rate_hz)
    samples: NDArray[np.float32] = tone.astype(np.float32)
    return samples


def _accepted(row: PredictionRow, labels: Sequence[str]) -> bool:
    probabilities = row["probabilities"]
    return (
        row["outcome"] == "returned"
        and row["status"] == "ok"
        and probabilities is not None
        and sorted(probabilities) == sorted(labels)
    )


def _refused(row: PredictionRow) -> bool:
    return (row["outcome"] == "raised" and row["error"] == "AnalysisUsageError") or (
        row["outcome"] == "returned" and row["status"] == "unreadable"
    )


def _observe_probe(observer: Observer, rate_hz: int) -> PredictionRow:
    return observer.observe("probe", f"probe!{rate_hz}", _probe_tone(rate_hz), rate_hz)


def probe_native_rates(
    observer: Observer, rates_hz: Sequence[int], model_labels: Sequence[str]
) -> tuple[int, ...]:
    """The rates of ``rates_hz`` the loaded comparator refuses, ascending.

    ``rates_hz`` are the distinct decoded, verified native rates other than 16 000 Hz
    of the scored rows, ascending; with none, nothing is observed. A probe at rate
    ``r`` is ``NATIVE_PROBE_SECONDS`` of ``NATIVE_PROBE_AMPLITUDE · sin(2π ·
    NATIVE_PROBE_FREQUENCY_HZ · n / r)`` as float32, observed as
    ``observer.observe("probe", f"probe!{r}", samples, r)``; L2 keeps that duration
    inside the call's ``min_duration_s`` and ``max_duration_s``. A probe row is
    accepted when it is ``returned``/``ok`` with keys exactly ``model_labels``.

    The check is controlled: first the same probe at 16 000 Hz (``probe!16000``) must
    be accepted, so the call is known to work on that content; otherwise the run stops
    with ``native_probe_inconclusive``, whatever the native probes would answer. Then
    each rate, ascending, is:

    - accepted, as above;
    - refused, which shows the call cannot take it (protocol 9, lines 512 to 514), only
      if the row is ``raised`` with ``error`` ``AnalysisUsageError`` (the analyser's
      argument check refusing the rate it was given) or ``returned`` with status
      ``unreadable`` (canonicalisation, the one step of the call that converts the
      input rate, refusing content it took at 16 kHz);
    - inconclusive otherwise: ``model_error`` (a backend failure after conversion),
      another raised class, ``timeout``, ``too_short``, ``too_long``, ``silent``,
      ``non_finite``, or ``ok`` with other keys.

    A rate above ``NATIVE_PROBE_MAX_RATE_HZ`` is inconclusive and its tone is not built.

    The public call names no rate in any status, so these two answers under a passing
    control are the only evidence of a refused rate it can give (O14).

    Probe rows are not archived.

    Raises:
        BenchError: ``native_probe_inconclusive`` for a control that is not accepted, or
            for the first rate that is inconclusive.
    """
    if not rates_hz:
        return ()
    if not _accepted(_observe_probe(observer, TARGET_SAMPLE_RATE_HZ), model_labels):
        raise BenchError("native_probe_inconclusive")
    refused: list[int] = []
    for rate in rates_hz:
        if rate > NATIVE_PROBE_MAX_RATE_HZ:
            raise BenchError("native_probe_inconclusive")
        row = _observe_probe(observer, rate)
        if _refused(row):
            refused.append(rate)
        elif not _accepted(row, model_labels):
            raise BenchError("native_probe_inconclusive")
    return tuple(sorted(refused))


def run_benchmark(
    request: RunRequest,
    *,
    observer_factory: ObserverFactory = open_observer,
    comparator_resolver: ComparatorResolver = default_comparator,
    code_version_provider: Callable[[], CodeVersion] = code_version,
    settings_provider: Callable[[], AppConfig] = reload_settings,
    repository: GitRepository | None = None,
    native_fallback_revision: str | None = NATIVE_FALLBACK_REVISION,
) -> RunOutcome:
    """Runs ADR 0003, decision 4, steps 1 to 13 in order; the first refusal wins.

    ``repository`` is where a plan is read (``designation.source_repository()`` when
    ``None``; read only with a plan).

    1. ``out`` or ``out.incomplete`` exists: ``output_exists``, nothing touched.
    2. ``load_bundle`` (L1 to L8).
    3. ``settings = settings_provider()`` and ``code = code_version_provider()``, each
       read once and used for the rest of the run.
    4. ``load_model_card(request.model)``, then ``check_against_bundle``; the
       comparator: ``load_model_card(request.comparator)``, or
       ``comparator_resolver(settings)`` when it is ``None``. On both paths the
       comparator card has ``artifact.profile`` ``fast`` and
       ``allow_legacy_baseline`` true, else ``comparator_invalid``; the analyser then
       verifies that artifact against the card (``open_observer``).
    5. With a plan: ``designation.read_designated_plan(repository,
       request.selection_plan, code.commit, code.clean_tree)`` (``plan_uncommitted``,
       decision 10), then the bytes are strict JSON, schema-valid and pass
       ``check_plan``. ``--own-recordings`` and ``--native-archive``
       (``predictions.parse_predictions``): strict JSON and schema-valid.
    6. ``settings.feature_flags`` equals ``FeatureFlags()`` (the backend extracts
       features by them) and ``preprocess.check_environment`` passes; else
       ``environment_mismatch``.
    7. With a plan: ``decision.check_plan_against_run`` (``plan_mismatch``), whose
       comparator artifact and card SHA-256 pin the comparator of either path of step
       4 and whose ``code_revision`` is ``code.commit``, a proper ancestor of the plan
       commit (step 5).
    8. ``run_audit`` with the model's ``assess_provenance``; if it failed, return with
       ``report_sha256`` ``None``: no observer is opened, nothing is written.
    9. ``verify_scored_audio`` (L9).
    10. Verify every scored row in ledger order (``bundle.scored_entries``, datasets in
        code-point order) before any observer is opened: ``decode_mono`` with the
        manifest's decoder succeeds, its decoded rate equals the row's
        ``native_sample_rate_hz``, and ``pcm16k_sha256`` of ``resample_16k`` equals the
        ledger's ``audio_sha256``; else ``audio_identity_mismatch``. The decoded rates
        are kept; nothing is observed at a rate that was not decoded and checked.
    11. Open one observer per configuration, in ``CONFIGURATIONS`` order, with
        ``observer_factory(card, call, settings)``: the model card for ``model``, the
        comparator card for ``fast@16k`` and ``fast@native``. ``probe_native_rates`` on
        the ``fast@native`` observer with the distinct verified rates of step 10 other
        than 16 000 Hz. A refused rate without ``--native-archive`` is
        ``native_rate_unsupported``; ``--native-archive`` when no rate is refused is
        ``usage``.
    12. For each scored row in the same order: decode and resample again, with the
        ledger hash checked again (``audio_identity_mismatch``); ``model`` and
        ``fast@16k`` observe the 16 kHz float32 samples at 16 000 Hz and ``fast@native``
        the step-3 float32 samples at the verified rate, unless the fallback archive
        replaces it (configuration flag ``confounded_code_revision``).
    13. Write the archives and ``inputs/`` copies into ``out.incomplete`` (the plan as
        the bytes read in step 5, ``replay.json`` ``selection_plan`` the plan
        reference and ``attempt`` the request's), score them with the code
        ``replay_run`` uses, write ``replay.json``, ``report.json`` and ``report.md``,
        rename ``out.incomplete`` to ``out``.

    A fallback archive is accepted only after ``probe_native_rates`` refused a rate,
    and only from ``native_fallback_revision`` (``NATIVE_FALLBACK_REVISION``), the
    commit the harness pins as the last whose inference path took a native rate:
    protocol 9 names the criterion, not a commit (O13). It is a
    ``ser.bench.predictions/v1`` file whose header has ``configuration``
    ``fast@native``, ``input_rate`` ``native``, the bundle's id, manifest and ledger
    digests, the comparator's ``model`` identity, the bundle's ``call`` and timeout,
    ``code.commit`` equal to ``native_fallback_revision`` and ``code.clean_tree`` true;
    its rows are exactly the scored rows. Otherwise ``run_invalid``. A refused rate with
    ``native_fallback_revision`` ``None`` is ``native_rate_unsupported`` whether or not
    an archive is given.

    Every scored row is read through ``bundle.audio_bytes`` (its ``source_sha256``
    checked on the bytes read) and decoded from those bytes, in step 10 and again in
    step 12, so the samples observed are the samples whose rate and hash were just
    verified; any failure to read, decode or match a scored row in either pass is
    ``audio_identity_mismatch``.

    Raises:
        BenchError: Any refusal above; ``out`` and ``out.incomplete`` then do not exist.
    """
    try:
        with staged_output(request.out) as staging:
            return _run(
                request,
                staging,
                observer_factory=observer_factory,
                comparator_resolver=comparator_resolver,
                code_version_provider=code_version_provider,
                settings_provider=settings_provider,
                repository=repository,
                native_fallback_revision=native_fallback_revision,
            )
    except _AuditFailed as failed:
        return RunOutcome(failed.audit, None)


class _AuditFailed(Exception):
    """Unwinds the staging directory when the audit fails; never leaves this module."""

    def __init__(self, audit: AuditResult) -> None:
        super().__init__("audit failed")
        self.audit = audit


@dataclass(frozen=True, slots=True)
class _Inputs:
    """What steps 2 to 7 read, each once."""

    bundle: LoadedBundle
    settings: AppConfig
    code: CodeVersion
    model: LoadedModelCard
    model_assessment: ProvenanceAssessment
    comparator: LoadedModelCard
    plan: SelectionPlan | None
    plan_bytes: bytes | None
    own_recordings: OwnRecordings | None
    own_recordings_bytes: bytes | None
    native_archive: bytes | None


def _strict(data: bytes, schema: SchemaId) -> object:
    document = canonical_json.loads_strict(data)
    schemas.validate(schema, document)
    return document


def _comparator(
    request: RunRequest, resolver: ComparatorResolver, settings: AppConfig, bundle: LoadedBundle
) -> LoadedModelCard:
    """Step 4's comparator; one whose label set the bundle does not hold as the card
    names it is ``comparator_invalid`` (the resolver derives against ``ser-8-v1`` only)."""
    card = resolver(settings) if request.comparator is None else load_model_card(request.comparator)
    artifact = card.card["artifact"]
    if artifact["profile"] != "fast" or artifact["allow_legacy_baseline"] is not True:
        raise ModelCardError("comparator_invalid")
    try:
        check_against_bundle(card, bundle)
    except ModelCardError:
        raise ModelCardError("comparator_invalid") from None
    return card


def _read_input(path: Path, error: BenchError) -> bytes:
    try:
        return path.read_bytes()
    except OSError:
        raise error from None


def _inputs(
    request: RunRequest,
    bundle: LoadedBundle,
    *,
    comparator_resolver: ComparatorResolver,
    code_version_provider: Callable[[], CodeVersion],
    settings_provider: Callable[[], AppConfig],
    repository: GitRepository | None,
) -> _Inputs:
    """Steps 3 to 6."""
    settings = settings_provider()
    code = code_version_provider()
    model = load_model_card(request.model)
    check_against_bundle(model, bundle)
    model = bind_training_rows(model, settings)
    comparator = bind_training_rows(
        _comparator(request, comparator_resolver, settings, bundle), settings
    )

    plan: SelectionPlan | None = None
    plan_bytes: bytes | None = None
    if request.selection_plan is not None:
        source = source_repository() if repository is None else repository
        plan_bytes = read_designated_plan(
            source, request.selection_plan, code["commit"], code["clean_tree"]
        )
        try:
            plan = cast(SelectionPlan, _strict(plan_bytes, "ser.bench.selection-plan/v1"))
        except ValueError:
            raise PlanError("plan_invalid") from None
        check_plan(plan)

    own: OwnRecordings | None = None
    own_bytes: bytes | None = None
    if request.own_recordings is not None:
        own_bytes = _read_input(request.own_recordings, PlanError("own_recordings_invalid"))
        try:
            own = cast(OwnRecordings, _strict(own_bytes, "ser.bench.own-recordings/v1"))
        except ValueError:
            raise PlanError("own_recordings_invalid") from None

    native: bytes | None = None
    if request.native_archive is not None:
        native = _read_input(request.native_archive, RunIntegrityError())
        parse_predictions(native)

    if settings.feature_flags != FeatureFlags():
        raise EnvironmentMismatchError()
    check_environment(bundle.manifest["preprocessing"])
    return _Inputs(
        bundle=bundle,
        settings=settings,
        code=code,
        model=model,
        model_assessment=assess_provenance(model, bundle),
        comparator=comparator,
        plan=plan,
        plan_bytes=plan_bytes,
        own_recordings=own,
        own_recordings_bytes=own_bytes,
        native_archive=native,
    )


def _check_plan(inputs: _Inputs, audit: AuditResult) -> None:
    """Step 7: the identity this run will observe, as ``replay_run`` rebuilds it."""
    if inputs.plan is None:
        return
    bundle = inputs.bundle
    preprocessing = bundle.manifest["preprocessing"]
    required = _required(bundle, audit.source_in_training)
    mixed = frozenset(
        language
        for language, datasets in required.items()
        if "ci_mixed_units" in language_interval_block(bundle, datasets)
    )
    model, comparator = inputs.model, inputs.comparator
    check_plan_against_run(
        inputs.plan,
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
            call=preprocessing["call"],
            timeout_seconds=preprocessing["timeout_seconds"],
            code=inputs.code,
            required_datasets=required,
            reference_labels={
                d: reference_labels(bundle, d) for ds in required.values() for d in ds
            },
            mixed_units=mixed,
        ),
    )


def _scored(bundle: LoadedBundle) -> list[SplitLedgerEntry]:
    """Every scored row, datasets in code-point order, each in ledger order."""
    return [
        entry
        for dataset in sorted(d["id"] for d in bundle.manifest["datasets"])
        for entry in scored_entries(bundle, dataset)
    ]


@dataclass(frozen=True, slots=True)
class _Verified:
    native: DecodedAudio
    """Steps 1 to 3 at the file's own rate, which is the row's ``native_sample_rate_hz``."""
    samples_16k: NDArray[np.float64]


def _verified(bundle: LoadedBundle, entry: SplitLedgerEntry) -> _Verified:
    """One scored row read, decoded and checked against the manifest and the ledger."""
    preprocessing = bundle.manifest["preprocessing"]
    try:
        row = row_for(bundle, entry["dataset"], entry["sample_id"])
        data = audio_bytes(bundle, row)
        decoded = decode_mono(io.BytesIO(data), row["segment"], preprocessing["decoder"])
    except (BenchError, KeyError, ValueError):
        raise AudioIdentityError() from None
    if decoded.sample_rate_hz != row["native_sample_rate_hz"]:
        raise AudioIdentityError()
    samples_16k = resample_16k(decoded, preprocessing["resampler"])
    if pcm16k_sha256(samples_16k) != entry["audio_sha256"]:
        raise AudioIdentityError()
    return _Verified(decoded, samples_16k)


def call_samples(samples: NDArray[np.float64]) -> NDArray[np.float32]:
    """The 2.1 output cast to float32 for the call (protocol 2.2), the same for every
    configuration.

    A finite sample beyond float32's range casts to an infinity of its sign, with no
    warning: the call receives the cast as 2.2 says, its conversion answers
    ``unreadable`` for non-finite samples, and the row is archived as that answer, a
    failed row (2.2, second paragraph; section 7)."""
    with np.errstate(over="ignore"):
        cast: NDArray[np.float32] = samples.astype(np.float32)
    return cast


def _check_fallback(
    data: bytes, inputs: _Inputs, entries: Sequence[SplitLedgerEntry], revision: str
) -> None:
    """The protocol 9 fallback archive binds this bundle, the comparator and the call,
    comes from ``revision`` with a clean tree and holds exactly the scored rows."""
    bundle = inputs.bundle
    preprocessing = bundle.manifest["preprocessing"]
    archive = parse_predictions(data)
    header = archive.header
    if not (
        header["configuration"] == "fast@native"
        and header["input_rate"] == "native"
        and header["bundle_id"] == bundle.manifest["bundle_id"]
        and header["manifest_sha256"] == bundle.manifest_sha256
        and header["split_ledger_sha256"] == bundle.split_ledger_sha256
        and schemas.json_equal(dict(header["model"]), dict(model_identity(inputs.comparator)))
        and schemas.json_equal(dict(header["call"]), dict(preprocessing["call"]))
        and schemas.json_equal(header["timeout_seconds"], preprocessing["timeout_seconds"])
        and header["code"]["commit"] == revision
        and header["code"]["clean_tree"] is True
        and [(r["dataset"], r["sample_id"]) for r in archive.rows]
        == [(e["dataset"], e["sample_id"]) for e in entries]
    ):
        raise RunIntegrityError()


def _archive(
    configuration: Configuration, card: LoadedModelCard, inputs: _Inputs, rows: list[PredictionRow]
) -> bytes:
    manifest = inputs.bundle.manifest
    header: PredictionsHeader = {
        "schema": SCHEMA_PREDICTIONS,
        "configuration": configuration,
        "bundle_id": manifest["bundle_id"],
        "manifest_sha256": inputs.bundle.manifest_sha256,
        "split_ledger_sha256": inputs.bundle.split_ledger_sha256,
        "model": archive_model(card),
        "input_rate": "native" if configuration == "fast@native" else "16k",
        "call": manifest["preprocessing"]["call"],
        "timeout_seconds": manifest["preprocessing"]["timeout_seconds"],
        "code": inputs.code,
        "rows": len(rows),
    }
    return serialise_predictions(PredictionsArchive(header, tuple(rows)))


def _observe(
    inputs: _Inputs,
    entries: Sequence[SplitLedgerEntry],
    rates_hz: Sequence[int],
    observer_factory: ObserverFactory,
    native_fallback_revision: str | None,
) -> dict[Configuration, bytes]:
    """Steps 11 and 12: the archive bytes of each configuration."""
    call = inputs.bundle.manifest["preprocessing"]["call"]
    cards: dict[Configuration, LoadedModelCard] = {
        "model": inputs.model,
        "fast@16k": inputs.comparator,
        "fast@native": inputs.comparator,
    }
    with ExitStack() as stack:
        observers = {
            c: stack.enter_context(observer_factory(cards[c], call, inputs.settings))
            for c in CONFIGURATIONS
        }
        native_rates = sorted(set(rates_hz) - {TARGET_SAMPLE_RATE_HZ})
        labels = inputs.comparator.card["label_set"]["labels"]
        refused = probe_native_rates(observers["fast@native"], native_rates, labels)
        fallback: bytes | None = None
        if refused:
            if native_fallback_revision is None or inputs.native_archive is None:
                raise BenchError("native_rate_unsupported")
            _check_fallback(inputs.native_archive, inputs, entries, native_fallback_revision)
            fallback = inputs.native_archive
        elif inputs.native_archive is not None:
            raise BenchUsageError("--native-archive without a refused native rate")
        observed: list[Configuration] = list(
            CONFIGURATIONS if fallback is None else CONFIGURATIONS[:2]
        )
        rows: dict[Configuration, list[PredictionRow]] = {c: [] for c in observed}
        for entry, verified in _second_pass(inputs.bundle, entries):
            dataset, sample_id = entry["dataset"], entry["sample_id"]
            at_16k = call_samples(verified.samples_16k)
            for configuration in observed:
                if configuration == "fast@native":
                    samples = call_samples(verified.native.samples)
                    rate = verified.native.sample_rate_hz
                else:
                    samples, rate = at_16k, TARGET_SAMPLE_RATE_HZ
                row = observers[configuration].observe(dataset, sample_id, samples, rate)
                rows[configuration].append(row)
    archives: dict[Configuration, bytes] = {
        c: _archive(c, cards[c], inputs, rows[c]) for c in observed
    }
    if fallback is not None:
        archives["fast@native"] = fallback
    return archives


def _second_pass(
    bundle: LoadedBundle, entries: Sequence[SplitLedgerEntry]
) -> Iterator[tuple[SplitLedgerEntry, _Verified]]:
    for entry in entries:
        yield entry, _verified(bundle, entry)


def _run(
    request: RunRequest,
    staging: Path,
    *,
    observer_factory: ObserverFactory,
    comparator_resolver: ComparatorResolver,
    code_version_provider: Callable[[], CodeVersion],
    settings_provider: Callable[[], AppConfig],
    repository: GitRepository | None,
    native_fallback_revision: str | None,
) -> RunOutcome:
    bundle = load_bundle(request.bundle)
    inputs = _inputs(
        request,
        bundle,
        comparator_resolver=comparator_resolver,
        code_version_provider=code_version_provider,
        settings_provider=settings_provider,
        repository=repository,
    )
    audit = run_audit(bundle, inputs.model_assessment)
    _check_plan(inputs, audit)
    if not audit.passed:
        raise _AuditFailed(audit)
    verify_scored_audio(bundle)
    entries = _scored(bundle)
    rates = {_verified(bundle, entry).native.sample_rate_hz for entry in entries}
    archives = _observe(inputs, entries, sorted(rates), observer_factory, native_fallback_revision)

    files: dict[str, bytes] = {
        f"{INPUTS_DIR}/model-card.json": inputs.model.card_bytes,
        f"{INPUTS_DIR}/comparator-card.json": inputs.comparator.card_bytes,
    }
    for role, card in (("model", inputs.model), ("comparator", inputs.comparator)):
        if card.inventory_bytes is not None:
            files[f"{INPUTS_DIR}/{role}-inventory.jsonl"] = card.inventory_bytes
    if inputs.plan_bytes is not None:
        files[f"{INPUTS_DIR}/selection-plan.json"] = inputs.plan_bytes
    if inputs.own_recordings_bytes is not None:
        files[f"{INPUTS_DIR}/own-recordings.json"] = inputs.own_recordings_bytes
    for configuration, name in PREDICTIONS_FILES.items():
        files[name] = archives[configuration]
    plan_ref = request.selection_plan
    scoring = ScoringInputs(
        bundle=bundle,
        audit=audit,
        model=inputs.model,
        model_assessment=inputs.model_assessment,
        comparator=inputs.comparator,
        comparator_assessment=assess_provenance(inputs.comparator, bundle),
        archives={c: parse_predictions(archives[c]) for c in CONFIGURATIONS},
        archive_sha256={c: canonical_json.sha256_hex(archives[c]) for c in CONFIGURATIONS},
        selection_plan=inputs.plan,
        selection_plan_sha256=(
            None if inputs.plan_bytes is None else canonical_json.sha256_hex(inputs.plan_bytes)
        ),
        selection_plan_ref=(
            None if plan_ref is None else {"commit": plan_ref.commit, "path": plan_ref.path}
        ),
        own_recordings=inputs.own_recordings,
        own_recordings_sha256=(
            None
            if inputs.own_recordings_bytes is None
            else canonical_json.sha256_hex(inputs.own_recordings_bytes)
        ),
        code=inputs.code,
    )
    replay = build_replay_manifest(
        scoring,
        attempt=request.attempt,
        platform=f"{sys.platform}-{platform.machine()}",
        scoring_code_sha256=scoring_code_sha256(),
    )
    files[REPLAY_MANIFEST_FILE] = canonical_json.dumps_document(replay)
    write_files(staging, files)
    scored = _load_run(request.bundle, staging, repository, native_fallback_revision)
    markdown = render_markdown(json.loads(scored.report_bytes))
    write_files(
        staging,
        {REPORT_FILE: scored.report_bytes, REPORT_MARKDOWN_FILE: markdown.encode("utf-8")},
    )
    return RunOutcome(
        audit,
        canonical_json.sha256_hex(scored.report_bytes),
        model_inventory_rows=len(inputs.model.inventory or ()),
        comparator_inventory_rows=len(inputs.comparator.inventory or ()),
    )


__all__ = [
    "ComparatorResolver",
    "ObserverFactory",
    "RunOutcome",
    "RunRequest",
    "call_samples",
    "code_version",
    "default_comparator",
    "probe_native_rates",
    "run_benchmark",
]
