"""``ser bench run``: audit, observe three configurations, score, write a run directory."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.audit import AuditResult
from ser._internal.bench.contracts import CallOptions, CodeVersion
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
    as ``observer.observe("probe", f"probe!{rate}", samples, rate)``. A rate is accepted
    iff the returned row is ``returned``/``ok`` with keys exactly ``model_labels``.
    Probe rows are not archived.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def run_benchmark(
    request: RunRequest,
    *,
    observer_factory: ObserverFactory = open_observer,
    comparator_resolver: ComparatorResolver = default_comparator,
    code_version_provider: Callable[[], CodeVersion] = code_version,
    settings_provider: Callable[[], AppConfig] = reload_settings,
) -> RunOutcome:
    """Runs ADR 0002, decision 4, steps 1 to 12 in order; the first refusal wins.

    1. ``out`` or ``out.incomplete`` exists: ``output_exists``, nothing touched.
    2. ``load_bundle`` (L1 to L8).
    3. ``settings = settings_provider()`` and ``code = code_version_provider()``, each
       read once and used for the rest of the run.
    4. ``load_model_card(request.model)``, then ``check_against_bundle``; the
       comparator: ``load_model_card(request.comparator)``, or
       ``comparator_resolver(settings)`` when it is ``None``.
    5. ``--selection-plan`` (``check_plan``), ``--own-recordings`` and
       ``--native-archive`` (``predictions.parse_predictions``), each strict JSON and
       schema-valid.
    6. ``settings.feature_flags`` equals ``FeatureFlags()`` (the backend extracts
       features by them) and ``preprocess.check_environment`` passes; else
       ``environment_mismatch``.
    7. With a plan, ``decision.check_plan_against_run`` (``plan_mismatch``).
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
        ``confounded_code_revision``). A decode failure of a scored row is
        ``audio_identity_mismatch``: the bundle builder found it decodable.
    12. Write the archives and ``inputs/`` copies into ``out.incomplete``, score them
        with the code ``replay_run`` uses, write ``replay.json``, ``report.json`` and
        ``report.md``, rename ``out.incomplete`` to ``out``.

    A fallback archive is a ``ser.bench.predictions/v1`` file whose header has
    ``configuration`` ``fast@native``, ``input_rate`` ``native``, the bundle's id,
    manifest and ledger digests, the comparator's ``model`` identity, the bundle's
    ``call`` and timeout, and a ``code.commit`` other than ``code.commit`` of this run;
    its rows are exactly the scored rows. Otherwise ``run_invalid``.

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
