"""``ser bench run``: audit, observe three configurations, score, write a run directory."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.audit import AuditResult
from ser._internal.bench.contracts import NATIVE_FALLBACK_REVISION, CallOptions, CodeVersion
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser._internal.bench.observe import Observer, open_observer
from ser._internal.bench.provenance import LoadedModelCard
from ser.config import AppConfig, reload_settings

type ObserverFactory = Callable[
    [LoadedModelCard, CallOptions, AppConfig], AbstractContextManager[Observer]
]
type ComparatorResolver = Callable[[AppConfig], LoadedModelCard]
"""Returns the default comparator card when ``--comparator`` is absent."""
type CommittedFileReader = Callable[[str, Path], bytes | None]
"""``(commit, path)`` to the bytes of ``path`` as committed at ``commit``, or ``None``."""


@dataclass(frozen=True, slots=True)
class RunRequest:
    bundle: Path
    model: Path
    comparator: Path | None
    """``None``: the installed ``fast`` model, resolved by ``ComparatorResolver``."""
    out: Path
    selection_plan: Path | None
    own_recordings: Path | None
    native_archive: Path | None = None
    """``--native-archive``: the ``fast@native`` archive of the protocol 9 fallback."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    audit: AuditResult
    report_sha256: str | None
    """``None`` when the audit failed and nothing was observed."""


def code_version() -> CodeVersion:
    """Commit and clean-tree state of the SER source if it is a git checkout, else
    ``commit: null, clean_tree: false``; SER, numpy and Python versions."""
    raise NotImplementedError(NOT_IMPLEMENTED)


def committed_file(commit: str, path: Path) -> bytes | None:
    """Bytes of ``path`` as committed at ``commit`` in the SER git checkout.

    The checkout is the one ``code_version`` reads. ``None`` if ``path`` resolves
    outside it or is not tracked at ``commit``; the working tree is never read.
    """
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

    ``rates_hz`` are the distinct native rates other than 16 000 Hz of the scored rows,
    ascending. Each probe is ``NATIVE_PROBE_SECONDS`` of ``NATIVE_PROBE_AMPLITUDE ·
    sin(2π · NATIVE_PROBE_FREQUENCY_HZ · n / rate)`` as float32 at that rate, observed
    as ``observer.observe("probe", f"probe!{rate}", samples, rate)``; L2 keeps that
    duration inside the call's ``min_duration_s`` and ``max_duration_s``. A rate is:

    - accepted if the row is ``returned``/``ok`` with keys exactly ``model_labels``;
    - refused, which proves the call cannot take it (protocol 9), if the row is
      ``raised`` or ``returned`` with status ``unreadable`` or ``model_error``;
    - neither, for any other row (``timeout``, ``too_short``, ``too_long``,
      ``silent``, ``non_finite``, or ``ok`` with other keys): a probe that says nothing
      about the rate.

    Probe rows are not archived.

    Raises:
        BenchError: ``native_probe_inconclusive`` for the first rate that is neither.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def run_benchmark(
    request: RunRequest,
    *,
    observer_factory: ObserverFactory = open_observer,
    comparator_resolver: ComparatorResolver = default_comparator,
    code_version_provider: Callable[[], CodeVersion] = code_version,
    settings_provider: Callable[[], AppConfig] = reload_settings,
    committed_file_reader: CommittedFileReader = committed_file,
    native_fallback_revision: str | None = NATIVE_FALLBACK_REVISION,
) -> RunOutcome:
    """Runs ADR 0002, decision 4, steps 1 to 12 in order; the first refusal wins.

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
    5. ``--selection-plan`` (``check_plan``), ``--own-recordings`` and
       ``--native-archive`` (``predictions.parse_predictions``), each strict JSON and
       schema-valid.
    6. ``settings.feature_flags`` equals ``FeatureFlags()`` (the backend extracts
       features by them) and ``preprocess.check_environment`` passes; else
       ``environment_mismatch``.
    7. With a plan: ``code.commit`` is not null, ``code.clean_tree`` is true and
       ``committed_file_reader(code.commit, request.selection_plan)`` returns exactly
       the plan's bytes, else ``plan_uncommitted``: the plan is a committed record at
       the commit that observes and scores, so it existed before any score of the
       run (protocol 10.5). Then ``decision.check_plan_against_run``
       (``plan_mismatch``), whose comparator artifact and card SHA-256 pin the
       comparator of either path of step 4.
    8. ``run_audit`` with the model's ``assess_provenance``; if it failed, return with
       ``report_sha256`` ``None``: no observer is opened, nothing is written.
    9. ``verify_scored_audio`` (L9).
    10. Open one observer per configuration, in ``CONFIGURATIONS`` order, with
        ``observer_factory(card, call, settings)``: the model card for ``model``, the
        comparator card for ``fast@16k`` and ``fast@native``. ``probe_native_rates`` on
        the ``fast@native`` observer with the distinct native rates of the scored rows
        other than 16 000 Hz. A refused rate without
        ``--native-archive`` is ``native_rate_unsupported``; ``--native-archive`` when
        no rate is refused is ``usage``.
    11. For each scored row in ledger order (``bundle.scored_entries``, datasets in
        code-point order): ``decode_mono`` with the manifest's decoder, ``resample_16k``,
        ``pcm16k_sha256`` equal to the ledger's (``audio_identity_mismatch``), then
        ``model`` and ``fast@16k`` observe the 16 kHz float32 samples at 16 000 Hz and
        ``fast@native`` the step-3 float32 samples at ``native_sample_rate_hz``, unless
        the fallback archive replaces it (configuration flag
        ``confounded_code_revision``). A decode failure of a scored row, or a decoded
        rate other than its ``native_sample_rate_hz``, is ``audio_identity_mismatch``,
        checked before any configuration observes the row: the bundle builder found it
        decodable at that rate, and the probe and ``fast@native`` use that rate.
    12. Write the archives and ``inputs/`` copies into ``out.incomplete``, score them
        with the code ``replay_run`` uses, write ``replay.json``, ``report.json`` and
        ``report.md``, rename ``out.incomplete`` to ``out``.

    A fallback archive is accepted only after ``probe_native_rates`` refused a rate,
    and only from ``native_fallback_revision``, the last native-capable commit protocol
    9 names (``NATIVE_FALLBACK_REVISION``). It is a ``ser.bench.predictions/v1`` file
    whose header has ``configuration`` ``fast@native``, ``input_rate`` ``native``, the
    bundle's id, manifest and ledger digests, the comparator's ``model`` identity, the
    bundle's ``call`` and timeout, ``code.commit`` equal to ``native_fallback_revision``
    and ``code.clean_tree`` true; its rows are exactly the scored rows. Otherwise
    ``run_invalid``. A refused rate with ``native_fallback_revision`` ``None`` is
    ``native_rate_unsupported`` whether or not an archive is given.

    Raises:
        BenchError: Any refusal above; ``out`` and ``out.incomplete`` then do not exist.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "CommittedFileReader",
    "ComparatorResolver",
    "ObserverFactory",
    "RunOutcome",
    "RunRequest",
    "code_version",
    "committed_file",
    "default_comparator",
    "probe_native_rates",
    "run_benchmark",
]
