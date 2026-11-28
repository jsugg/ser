"""``ser bench run``: audit, observe three configurations, score, write a run directory."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.audit import AuditResult
from ser._internal.bench.contracts import NATIVE_FALLBACK_REVISION, CallOptions, CodeVersion
from ser._internal.bench.designation import GitRepository, PlanRef
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.observe import Observer, open_observer
from ser._internal.bench.provenance import LoadedModelCard
from ser.config import AppConfig, reload_settings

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


def code_version() -> CodeVersion:
    """Commit and clean-tree state of the SER source if it is a git checkout, else
    ``commit: null, clean_tree: false``; SER, numpy and Python versions."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def default_comparator(settings: AppConfig) -> LoadedModelCard:
    """The installed ``fast`` model, located with ``settings`` as ``load`` would.

    Its card comes from ``provenance.derive_comparator_card``: the artifact's own
    manifest, the legacy pin of decision 3 and provenance ``unknown``.

    Raises:
        ModelCardError: ``comparator_invalid`` if no ``fast`` model is installed or its
            manifest breaks the legacy pin.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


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

    The public call names no rate in any status, so these two answers under a passing
    control are the only evidence of a refused rate it can give (O14).

    Probe rows are not archived.

    Raises:
        BenchError: ``native_probe_inconclusive`` for a control that is not accepted, or
            for the first rate that is inconclusive.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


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

    Raises:
        BenchError: Any refusal above; ``out`` and ``out.incomplete`` then do not exist.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "ComparatorResolver",
    "ObserverFactory",
    "RunOutcome",
    "RunRequest",
    "code_version",
    "default_comparator",
    "probe_native_rates",
    "run_benchmark",
]
