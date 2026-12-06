"""Identifiers, fixed file names and typed shapes of every benchmark file (ADR 0003).

Every key of every shape is always present; a value that does not exist is JSON
``null``, never a missing key. The JSON Schemas in ``schemas/`` are the machine-checked
form of these shapes.
"""

from __future__ import annotations

from typing import Final, Literal, NotRequired, TypedDict

from ser.profiles import ProfileName
from ser.runtime.schema import UtteranceStatus

PROTOCOL_ID: Final = "ser-bench-protocol"
PROTOCOL_VERSION: Final = 1
PROTOCOL_DOCUMENT_SHA256: Final = "04c1c6a9f1cfd5ed950a7b17839c8511daffac64ddf813d7d1cc305531d7e062"
"""SHA-256 of ``docs/benchmark-protocol.md`` this harness implements; a bundle naming
another protocol document is refused (``protocol_mismatch``)."""

SOURCE_POLICY_SHA256: Final = "676e3bb6fccd89373237e31d873057231584d254f1f6f1387f52e33fa1621f2e"
"""SHA-256 of the source policy file protocol section 3 pins; a bundle whose
``source_policy_sha256`` differs is refused (load check L5)."""
SCHEMA_SOURCE_POLICY: Final = "ser.bench.source-policy/v1"

SCHEMA_BUNDLE: Final = "ser.bench.bundle/v1"
SCHEMA_BUNDLE_ROWS: Final = "ser.bench.bundle-rows/v1"
SCHEMA_SPLIT_LEDGER: Final = "ser.bench.split-ledger/v1"
SCHEMA_IDENTITY_LEDGER: Final = "ser.bench.identity-ledger/v1"
SCHEMA_DATASET_CARD: Final = "ser.bench.dataset-card/v1"
SCHEMA_MODEL_CARD: Final = "ser.bench.model-card/v1"
SCHEMA_TRAINING_INVENTORY: Final = "ser.bench.training-inventory/v1"
SCHEMA_STAGED_TRAINING_INVENTORY: Final = "ser.bench.training-inventory/v2"
CALIBRATION_ROWS_NOT_RECORDED: Final = "calibration_rows_not_recorded"
SCHEMA_PREDICTIONS: Final = "ser.bench.predictions/v1"
SCHEMA_REPORT: Final = "ser.bench.report/v1"
SCHEMA_REPLAY_MANIFEST: Final = "ser.bench.replay-manifest/v1"
SCHEMA_SELECTION_PLAN: Final = "ser.bench.selection-plan/v1"
SCHEMA_SELECTION: Final = "ser.bench.selection/v1"
SCHEMA_COMPARISON: Final = "ser.bench.comparison/v1"
SCHEMA_OWN_RECORDINGS: Final = "ser.bench.own-recordings/v1"
SCHEMA_COST_EVIDENCE: Final = "ser.bench.cost-evidence/v1"
SCHEMA_QUALIFICATION_RECORD: Final = "ser.bench.qualification-record/v1"

type SchemaId = Literal[
    "ser.bench.bundle/v1",
    "ser.bench.bundle-rows/v1",
    "ser.bench.comparison/v1",
    "ser.bench.cost-evidence/v1",
    "ser.bench.dataset-card/v1",
    "ser.bench.identity-ledger/v1",
    "ser.bench.model-card/v1",
    "ser.bench.own-recordings/v1",
    "ser.bench.predictions/v1",
    "ser.bench.qualification-record/v1",
    "ser.bench.replay-manifest/v1",
    "ser.bench.report/v1",
    "ser.bench.run-log/v1",
    "ser.bench.selection/v1",
    "ser.bench.selection-plan/v1",
    "ser.bench.split-ledger/v1",
    "ser.bench.training-inventory/v1",
    "ser.bench.training-inventory/v2",
]

PREPROCESSING_CONTRACT: Final = "ser-preproc-v1"
AUDIO_HASH_CONTRACT: Final = "pcm16k-s16le-v1"
REFERENCE_LABEL_SET_ID: Final = "ser-8-v1"
TARGET_SAMPLE_RATE_HZ: Final = 16_000
SPLIT_SEED: Final = 17
BOOTSTRAP_RESAMPLES: Final = 10_000
DECIMAL_PLACES: Final = 6
NO_PREDICTION: Final = "no_prediction"
BENCHMARK_LANGUAGES: Final[tuple[str, ...]] = ("en", "es")
REFERENCE_LABELS: Final[tuple[str, ...]] = (
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)
"""``label_sets["ser-8-v1"]`` of every bundle, in this order (load check L5)."""
DECODER_NAME: Final = "soundfile"
DECODER_OPTIONS: Final[dict[str, str | bool]] = {"always_2d": True, "dtype": "float64"}
"""``soundfile.read(path, always_2d=True, dtype="float64")``; the manifest pins these."""
RESAMPLER_NAME: Final = "librosa"
RESAMPLER_OPTIONS: Final[dict[str, str | int | bool]] = {
    "axis": -1,
    "fix": True,
    "res_type": "soxr_hq",
    "scale": False,
}
"""``librosa.resample(y, orig_sr=r, target_sr=16000, axis=-1, res_type="soxr_hq", fix=True,
scale=False)``; the manifest pins these."""
NATIVE_PROBE_SECONDS: Final = 1
NATIVE_PROBE_FREQUENCY_HZ: Final = 440
NATIVE_PROBE_AMPLITUDE: Final = 0.5
"""The native-rate probe of decision 4: one second of a 440 Hz sine of amplitude 0.5,
float32 mono, generated at each probed rate as ``0.5 * sin(2*pi*440*n/rate)``. Load
check L2 requires ``min_duration_s <= NATIVE_PROBE_SECONDS <= max_duration_s``, so the
analyser never answers ``too_short`` or ``too_long`` to a probe."""
NATIVE_FALLBACK_REVISION: Final[str | None] = None
"""The last commit whose inference path took a native rate (protocol 9), the only
commit a ``fast@native`` fallback archive may come from. ``None`` while this revision's
public call takes native rates: then no fallback archive is accepted. The change that
makes the public call refuse a native rate sets it to the last commit shown to take
them (O13)."""
PROTOCOL_TIMEOUT_SECONDS: Final = 120
"""``preprocessing.timeout_seconds`` and ``timeout_floor_s``, exactly (load check L2)."""
ANALYSIS_CONFIG_POSITIVE: Final[tuple[str, ...]] = (
    "max_duration_s",
    "min_duration_s",
    "timeout_floor_s",
    "timeout_per_audio_second",
    "worker_start_timeout_s",
)
"""Call settings the public analyser requires strictly above 0 (load check L2)."""
ANALYSIS_CONFIG_SILENCE_MAX_DBFS: Final = 0
"""``silence_rms_dbfs`` at most this (load check L2)."""
ANALYSIS_CONFIG_INTEGER_RANGES: Final[dict[str, tuple[int, int | None]]] = {
    "max_threads": (1, None),
    "worker_nice": (0, 19),
}
"""Call settings the public analyser requires to be integers, with inclusive bounds
(``None``: unbounded); a JSON number with a fraction part or exponent, ``1.0`` included,
is refused at L2. These and the two constants above are ``AnalysisConfig``'s bounds
(ADR 0001, decision 13), pinned against the analyser by
``test_bundle_load.py::test_the_call_bounds_are_the_public_analysers``."""
LEGACY_LABEL_SET_PREFIX: Final = "labels:"
LEGACY_LABEL_SET_ALIAS_PREFIX: Final = "labels-"
"""A card's ``label_set.id`` for labels no bundle label set has: ``labels-<h>-<k>-v1``,
with ``labels:<h>`` the public loader's id of those labels and ``k`` their count, a
``<name>-<count>-v<version>`` id every schema accepts (protocol 4.1, decision 3)."""
LISTING_WHOLE_FILE: Final = "-"
"""The bounds field of a whole-file record in ``listings/<dataset>.txt`` (decision 1)."""
LISTINGS_DIR: Final = "listings"
SYNTHETIC_DATASET_PREFIX: Final = "synth-"
"""Dataset ids of generated test bundles; protocol section 3's table does not apply."""

BUNDLE_MANIFEST_FILE: Final = "manifest.json"
BUNDLE_ROWS_FILE: Final = "manifest-rows.jsonl"
SPLIT_LEDGER_FILE: Final = "split-ledger.jsonl"
IDENTITY_LEDGER_FILE: Final = "identity-ledger.jsonl"
CARDS_DIR: Final = "cards"
RECORDS_DIR: Final = "records"
AUDIO_DIR: Final = "audio"

REPORT_FILE: Final = "report.json"
REPORT_MARKDOWN_FILE: Final = "report.md"
REPLAY_MANIFEST_FILE: Final = "replay.json"
PREDICTIONS_DIR: Final = "predictions"
INPUTS_DIR: Final = "inputs"
STAGING_SUFFIX: Final = ".incomplete"

type Configuration = Literal["model", "fast@16k", "fast@native"]
type Baseline = Literal["chance", "majority"]
type ResultKey = Literal["chance", "fast@16k", "fast@native", "majority", "model"]
CONFIGURATIONS: Final[tuple[Configuration, ...]] = ("model", "fast@16k", "fast@native")
PREDICTIONS_FILES: Final[dict[Configuration, str]] = {
    "model": "predictions/model.jsonl",
    "fast@16k": "predictions/fast-16k.jsonl",
    "fast@native": "predictions/fast-native.jsonl",
}

type DatasetRole = Literal["train_dev_test", "test_only", "training_only"]
type Split = Literal["train", "dev", "test", "excluded"]
type LedgerReason = Literal[
    "assigned",
    "decode_invalid",
    "duplicate_conflicting_label",
    "duplicate_identity_conflict",
    "duplicate_same_label",
    "empty_partition",
    "identity_quarantined",
    "label_not_from_source",
    "label_not_scored",
    "native_speaker_disjoint_split",
    "no_speaker_identity",
    "speaker_in_training_partition",
    "test_only_dataset",
    "too_few_speaker_groups",
    "training_only_dataset",
]
type ProvenanceLevel = Literal["verified", "declared", "unknown"]
type AuditProvenance = Literal["verified", "declared", "unknown", "not_checked"]
type Distribution = Literal["public", "private"]
type Outcome = Literal["returned", "raised", "non_finite"]
type InputRate = Literal["16k", "native"]
type ResamplingUnit = Literal["speaker_group", "row"]
type DatasetFlag = Literal[
    "ci_utterance_unit",
    "degenerate_label_set",
    "identity_unresolved",
    "source_in_training",
    "underpowered",
]
type ResultFlag = Literal[
    "ci_undefined",
    "degenerate_label_set",
    "majority_from_test",
    "overlap_unverified",
    "provenance_declared",
    "provenance_unknown",
    "separation_unverified",
    "test_overlap",
]
type LanguageFlag = Literal["ci_mixed_units", "ci_undefined", "ci_unavailable_shared_groups"]
type ConfigurationFlag = Literal["confounded_code_revision"]


class ProtocolRef(TypedDict):
    id: Literal["ser-bench-protocol"]
    version: Literal[1]
    document_sha256: str


class Codec(TypedDict):
    """A decoder or resampler: package name and version, plus native libraries."""

    name: str
    version: str
    components: dict[str, str]


class Decoder(Codec):
    """``name`` is ``DECODER_NAME`` and ``options`` equal ``DECODER_OPTIONS``."""

    options: dict[str, str | int | float | bool | None]


class Resampler(Codec):
    """``name`` is ``RESAMPLER_NAME`` and ``options`` equal ``RESAMPLER_OPTIONS``."""

    options: dict[str, str | int | float | bool | None]


class AnalysisCallConfig(TypedDict):
    """Every ``AnalysisConfig`` field the harness sets; ``targets`` stay default."""

    min_duration_s: float
    max_duration_s: float
    timeout_floor_s: float
    timeout_per_audio_second: float
    silence_rms_dbfs: float
    isolation: Literal["worker"]
    max_threads: int
    worker_nice: int
    worker_start_timeout_s: float


class CallOptions(TypedDict):
    language: None
    analysis_config: AnalysisCallConfig


class Preprocessing(TypedDict):
    contract: Literal["ser-preproc-v1"]
    decoder: Decoder
    resampler: Resampler
    target_sample_rate_hz: Literal[16000]
    timeout_seconds: float
    call: CallOptions


class Contracts(TypedDict):
    preprocessing: Literal["ser-preproc-v1"]
    audio_hash: Literal["pcm16k-s16le-v1"]
    rows: Literal["ser.bench.bundle-rows/v1"]
    split_ledger: Literal["ser.bench.split-ledger/v1"]
    identity_ledger: Literal["ser.bench.identity-ledger/v1"]
    dataset_card: Literal["ser.bench.dataset-card/v1"]


class BundleDataset(TypedDict):
    id: str
    language: str
    role: DatasetRole
    label_set_id: str | None
    speaker_identity: bool
    card_sha256: str
    qualification_record_sha256: str | None
    source_revision: str
    """The source revision the dataset is built from; its card's ``revision``."""
    source_listing_sha256: str
    """SHA-256 of ``listings/<id>.txt``: the pinned source listing, one record per source
    row, whose zero-based line index is ``<n>`` in ``<id>!<n>`` (decision 1)."""


class BundleManifest(TypedDict):
    """``manifest.json`` of a bundle (ADR 0003, decision 1)."""

    schema: Literal["ser.bench.bundle/v1"]
    bundle_id: str
    protocol: ProtocolRef
    contracts: Contracts
    preprocessing: Preprocessing
    split_seed: Literal[17]
    rows_sha256: str
    split_ledger_sha256: str
    identity_ledger_sha256: str
    source_policy_sha256: str
    label_sets: dict[str, list[str]]
    datasets: list[BundleDataset]


class QualificationRecord(TypedDict):
    """``records/<dataset>.json``: a candidate's admission record (protocol 3)."""

    schema: Literal["ser.bench.qualification-record/v1"]
    dataset: str
    source_url: str
    source_revision: str
    raw_category_source: str
    raw_category_inventory: dict[str, int]
    """Normalised raw category to the number of source rows that carry it."""
    speaker_id_per_row: bool
    files: int
    listing_sha256: str


class Segment(TypedDict):
    start: int
    end: int


class BundleRow(TypedDict):
    """One line of ``manifest-rows.jsonl``."""

    sample_id: str
    dataset: str
    audio_path: str | None
    segment: Segment | None
    source_sha256: str | None
    native_sample_rate_hz: int | None
    official_split: Literal["train", "dev", "test"] | None
    raw_category: str | None
    """The source's category string, case-folded where protocol 4.1 says so, as the
    card's ``raw_category_source`` reads it; null when it cannot be read."""


class SplitLedgerEntry(TypedDict):
    """One line of the split ledger, exactly protocol section 5.5."""

    audio_sha256: str | None
    dataset: str
    label: str | None
    language: str
    reason: LedgerReason
    sample_id: str
    speaker_group: str | None
    split: Split


class IdentityRowEntry(TypedDict):
    kind: Literal["row"]
    dataset: str
    sample_id: str
    nodes: list[str]


class IdentityAliasEntry(TypedDict):
    kind: Literal["alias"]
    nodes: list[str]
    card: str


class IdentityPairEntry(TypedDict):
    kind: Literal["pair"]
    datasets: list[str]
    shares: list[Literal["recordings", "speakers"]]
    status: Literal["resolved", "unresolved"]


type IdentityLedgerEntry = IdentityRowEntry | IdentityAliasEntry | IdentityPairEntry


class OfficialSplit(TypedDict):
    exists: bool
    speaker_disjoint: bool
    evidence_url: str | None
    """Where the source documents its split; non-null iff ``exists``."""


class MayShare(TypedDict):
    """Listed on both cards with the same ``shares`` (load check L4)."""

    dataset: str
    shares: list[Literal["recordings", "speakers"]]


class DatasetCard(TypedDict):
    """``cards/<dataset>.json``: protocol section 3, plus what sections 5 and 6 read."""

    schema: Literal["ser.bench.dataset-card/v1"]
    dataset: str
    source_url: str
    revision: str
    licence_id: str
    catalogue_policy: str
    native_sample_rates_hz: list[int]
    row_count: int
    speaker_identity: bool
    official_split: OfficialSplit
    source_collections: list[str]
    may_share: list[MayShare]
    same_identity: list[list[str]]
    raw_category_source: str
    """Where in the source the raw category of a row is read (a field or path rule)."""
    category_map: dict[str, str]
    """Raw category to label of the dataset's label set (protocol 4.1). A raw category
    that is not a key is ``label_not_scored``. Empty for a training-only dataset."""


class EncoderRuntimeRef(TypedDict):
    kind: Literal["onnx-int8"]
    onnx_sha256: str
    onnx_size_bytes: int


class CalibrationRef(TypedDict):
    """Temperature and ECE from the artifact as ``repr(float)`` strings, with zero as ``0.0``."""

    method: Literal["temperature_scaling"]
    fitted_on: Literal["dev"]
    n_samples: int
    temperature: str
    pre_ece: str
    post_ece: str


class ArtifactRef(TypedDict):
    path: str
    sha256: str
    profile: ProfileName
    allow_legacy_baseline: bool
    encoder_runtime: NotRequired[EncoderRuntimeRef]
    calibration: NotRequired[CalibrationRef]


class LabelSetRef(TypedDict):
    """``id`` is the benchmark alias; ``public_id`` is what the public loader reports.

    ``public_id`` equals ``ModelManifest.identity.label_set_id``: for a legacy artifact
    without a declared id it is ``labels:<sha256>`` of the sorted labels (decision 3).
    """

    id: str
    public_id: str
    labels: list[str]


class FileRef(TypedDict):
    path: str
    sha256: str


class PublisherList(TypedDict):
    url: str
    quote: str


class TrainingStage(TypedDict):
    name: str
    source_collections: list[str]
    all_rows_known: bool


class Provenance(TypedDict):
    level: ProvenanceLevel
    inventory: FileRef | None
    publisher_list: PublisherList | None
    stages: list[TrainingStage]
    named: list[str]
    calibrator_sha256: str | None
    qualifier: NotRequired[Literal["calibration_rows_not_recorded"]]


class ModelCard(TypedDict):
    """What ``--model`` and ``--comparator`` name (ADR 0003, decision 3)."""

    schema: Literal["ser.bench.model-card/v1"]
    model_id: str
    card_id: NotRequired[str]
    notes: NotRequired[str]
    artifact: ArtifactRef
    label_set: LabelSetRef
    distribution: Distribution
    provenance: Provenance


class TrainingInventoryEntry(TypedDict):
    """An utterance used in one stage, with its available identities."""

    stage: str
    sample_id: str | None
    audio_sha256: str | None
    schema: NotRequired[Literal["ser.bench.training-inventory/v2"]]


class CodeVersion(TypedDict):
    commit: str | None
    clean_tree: bool
    ser_version: str
    numpy_version: str
    python_version: str


class ModelIdentityRef(TypedDict):
    artifact_sha256: str
    model_id: str
    label_set_id: str
    public_label_set_id: str
    labels: list[str]
    profile: ProfileName
    training_rows_sha256: NotRequired[str]
    """In an archive header only: the digest the observed artifact records, if any."""


class PredictionsHeader(TypedDict):
    """First line of a predictions archive."""

    schema: Literal["ser.bench.predictions/v1"]
    configuration: Configuration
    bundle_id: str
    manifest_sha256: str
    split_ledger_sha256: str
    model: ModelIdentityRef
    input_rate: InputRate
    call: CallOptions
    timeout_seconds: float
    code: CodeVersion
    rows: int


class PredictionRow(TypedDict):
    """Every later line: one observation, probabilities as ``repr(float)`` strings."""

    dataset: str
    sample_id: str
    outcome: Outcome
    status: UtteranceStatus | None
    error: str | None
    probabilities: dict[str, str] | None


class Interval(TypedDict):
    lower: str
    upper: str


class Intervals(TypedDict):
    uar: Interval | None
    macro_f1: Interval | None
    ece: Interval | None


class PerClass(TypedDict):
    label: str
    support: int
    recall: str
    precision: str
    f1: str


class ConfusionRow(TypedDict):
    label: str
    counts: list[int]


class Confusion(TypedDict):
    columns: list[str]
    rows: list[ConfusionRow]


class EceBin(TypedDict):
    bin: int
    lower: str
    upper: str
    count: int
    accuracy: str | None
    confidence: str | None


class DatasetResult(TypedDict):
    scored_labels: list[str]
    rows_label_not_in_model: int
    n_rows: int
    n_failed: int | None
    coverage: str | None
    mean_out_of_set_mass: str | None
    uar: str | None
    macro_f1: str | None
    accuracy: str | None
    ece: str | None
    per_class: list[PerClass]
    confusion: Confusion | None
    ece_bins: list[EceBin] | None
    intervals: Intervals
    flags: list[ResultFlag]


class ReportDataset(TypedDict):
    id: str
    language: str
    role: DatasetRole
    label_set_id: str
    flags: list[DatasetFlag]
    resampling_unit: ResamplingUnit
    n_units: int
    n_speakers: int | None
    reference_labels: list[str]
    labels_without_test_rows: list[str]
    results: dict[str, DatasetResult]


class LanguageResult(TypedDict):
    uar: str | None
    macro_f1: str | None
    ece: str | None
    n_rows: int | None
    n_failed: int | None
    coverage: str | None
    intervals: Intervals
    flags: list[LanguageFlag]


class ReportLanguage(TypedDict):
    language: str
    required_datasets: list[str]
    chance: str | None
    flags: list[LanguageFlag]
    results: dict[str, LanguageResult]


class AcceptanceConditions(TypedDict):
    uar_vs_chance: bool
    uar_vs_comparator: bool
    ece: bool
    no_failed_rows: bool
    own_recordings: bool


class ComparatorDataset(TypedDict):
    """``fast@16k`` rescored on ``K*_d`` for U11, apart from its descriptive result."""

    dataset: str
    scored_labels: list[str]
    uar: str | None


class AcceptanceLanguage(TypedDict):
    language: str
    uar: str | None
    chance: str | None
    comparator_uar: str | None
    """Mean of ``comparator_datasets`` UAR over ``D_ℓ``; null if any is null. Computed with
    or without a plan; condition ``uar_vs_comparator`` uses it only when frozen."""
    comparator_datasets: list[ComparatorDataset]
    ece: str | None
    n_failed: int | None
    own_recordings_turns: int | None
    model_flags_on_required: list[ResultFlag]
    conditions: AcceptanceConditions


class OwnRecordingsStatus(TypedDict):
    status: Literal["recorded", "not_recorded"] | None
    turns: int | None


class Acceptance(TypedDict):
    selection_plan_sha256: str | None
    comparator_frozen: bool
    label_set_is_reference: bool
    languages: list[AcceptanceLanguage]
    portuguese_own_recordings: OwnRecordingsStatus
    accepted: bool
    """``label_set_is_reference``, ``comparator_frozen``, every condition of every
    language true, and a ``pt`` entry present in the own-recordings file
    (``decision.portuguese_recorded``). The ``pt`` status and turn count are reported
    and decide nothing (10.4, last paragraph; O9)."""


class ReportBundle(TypedDict):
    id: str
    manifest_sha256: str
    split_ledger_sha256: str
    identity_ledger_sha256: str
    contracts: Contracts


class ReportModel(ModelIdentityRef):
    provenance: ProvenanceLevel
    distribution: Distribution
    card_sha256: str
    training_inventory_sha256: str | None
    provenance_qualifier: NotRequired[Literal["calibration_rows_not_recorded"]]
    provenance_reason: NotRequired[str]
    provenance_test_overlap_rows: NotRequired[int]


class ReportConfiguration(TypedDict):
    id: Configuration
    artifact_sha256: str
    input_rate: InputRate
    call: CallOptions
    timeout_seconds: float
    code_revision: str | None
    sample_rates_fed_hz: list[int]
    predictions_sha256: str
    flags: list[ConfigurationFlag]


class ReportAudit(TypedDict):
    result: Literal["PASS"]
    text: str


class Report(TypedDict):
    """``report.json`` (ADR 0003, decision 5)."""

    schema: Literal["ser.bench.report/v1"]
    protocol: ProtocolRef
    bundle: ReportBundle
    code: CodeVersion
    model: ReportModel
    comparator: ReportModel
    configurations: list[ReportConfiguration]
    audit: ReportAudit
    datasets: list[ReportDataset]
    languages: list[ReportLanguage]
    acceptance: Acceptance
    replay_manifest_sha256: str


class BoundFile(TypedDict):
    """A file a run read or wrote, by its name inside the run directory."""

    name: str
    role: str
    sha256: str


class ReplayBundle(TypedDict):
    id: str
    manifest_sha256: str
    rows_sha256: str
    split_ledger_sha256: str
    identity_ledger_sha256: str
    dataset_cards: dict[str, str]


class ReplayEnvironment(TypedDict):
    """Recorded, never compared: ``platform`` is ``sys.platform + "-" + platform.machine()``."""

    decoder: Codec
    resampler: Codec
    platform: str


class SelectionPlanRef(TypedDict):
    """``<commit>:<path>`` of a designated plan (``designation.PlanRef``)."""

    commit: str
    path: str


class ReplayManifest(TypedDict):
    """``replay.json``: every score-affecting input, by SHA-256 (decision 7)."""

    schema: Literal["ser.bench.replay-manifest/v1"]
    protocol: ProtocolRef
    bundle: ReplayBundle
    files: list[BoundFile]
    observation_code: CodeVersion
    environment: ReplayEnvironment
    split_seed: Literal[17]
    bootstrap_resamples: Literal[10000]
    scoring_code_sha256: str
    """``replay.scoring_code_sha256()`` of the observing process; replay refuses another
    (``environment_mismatch``)."""
    selection_plan: SelectionPlanRef | None
    """The designated plan the run read (decision 10); null without a plan."""
    attempt: str | None
    """``--attempt``: the attempt id of the run's log line (decision 10); null without one."""


class PlanCandidate(TypedDict):
    artifact_sha256: str
    card_sha256: str
    label_set_id: str
    provenance: ProvenanceLevel


class PlanComparator(TypedDict):
    artifact_sha256: str
    card_sha256: str
    call: CallOptions
    timeout_seconds: float
    code_revision: str
    """The scoring revision ``S``, a proper ancestor of the plan's commit (decision 10)."""


class PlanLanguage(TypedDict):
    language: str
    required_datasets: list[str]
    scored_labels: dict[str, list[str]]


class PlanThresholds(TypedDict):
    chance_multiple: str
    comparator_margin: str
    ece_max: str
    own_recordings_min_turns: int
    decimal_places: int


class Familywise(TypedDict):
    """``candidate_pairs = C(n, 2)``; ``m = candidate_pairs * required_contrasts``, 0 allowed."""

    candidate_pairs: int
    required_contrasts: int
    m: int


class SelectionPlan(TypedDict):
    """``ser.bench.selection-plan/v1``, frozen in its designated commit before any score
    of its cohort (protocol 10.5; decision 10)."""

    schema: Literal["ser.bench.selection-plan/v1"]
    protocol: ProtocolRef
    bundle: dict[str, str]
    candidates: list[PlanCandidate]
    comparator: PlanComparator
    languages: list[PlanLanguage]
    thresholds: PlanThresholds
    familywise: Familywise
    cost_evidence_sha256: str


class Contrast(TypedDict):
    basis: Literal["language", "dataset"]
    id: str
    lower: str | None
    upper: str | None


class PairComparison(TypedDict):
    a: str
    b: str
    contrasts: list[Contrast]
    a_beats_b: bool
    b_beats_a: bool


class SelectionCandidate(TypedDict):
    artifact_sha256: str
    report_sha256: str
    predictions_sha256: str
    eligible: bool
    ineligible_because: list[
        Literal["label_set", "provenance", "model_flags", "acceptance", "missing_run"]
    ]
    wins: int


class Selection(TypedDict):
    """``ser.bench.selection/v1``: confirmatory comparisons and the selected candidate."""

    schema: Literal["ser.bench.selection/v1"]
    plan_commit: str
    plan_path: str
    plan_sha256: str
    run_log_commit: str
    run_log_path: str
    run_log_sha256: str
    cost_evidence_sha256: str
    files: list[BoundFile]
    tail_levels: list[str]
    candidates: list[SelectionCandidate]
    comparisons: list[PairComparison]
    selected: str | None
    tie_break: list[str]


class ComparedRun(TypedDict):
    artifact_sha256: str
    card_sha256: str
    report_sha256: str
    predictions_sha256: str


class ComparisonDataset(TypedDict):
    dataset: str
    scored_labels: list[str]
    delta_uar: str | None
    interval: Interval | None
    flags: list[str]


class ComparisonLanguage(TypedDict):
    language: str
    cohort: list[str]
    delta_uar: str | None
    interval: Interval | None
    flags: list[str]


class Comparison(TypedDict):
    """``ser.bench.comparison/v1``: a descriptive comparison; it decides nothing."""

    schema: Literal["ser.bench.comparison/v1"]
    descriptive: Literal[True]
    basis: Literal["reference", "common"]
    a: ComparedRun
    b: ComparedRun
    plan_sha256: str | None
    run_log_commit: str
    run_log_path: str
    run_log_sha256: str
    files: list[BoundFile]
    datasets: list[ComparisonDataset]
    languages: list[ComparisonLanguage]


class OwnRecordingsLanguage(TypedDict):
    """``turns`` is an integer for ``recorded``; for ``not_recorded`` an integer (zero
    included) or null, the kit having reported no count."""

    language: Literal["en", "es", "pt"]
    status: Literal["recorded", "not_recorded"]
    turns: int | None


class OwnRecordings(TypedDict):
    """Own-recordings status. Older exports omit the profile."""

    schema: Literal["ser.bench.own-recordings/v1"]
    languages: list[OwnRecordingsLanguage]
    profile: NotRequired[Literal["fast", "medium", "accurate"]]


class CostCandidate(TypedDict):
    artifact_sha256: str
    p95_seconds_per_audio_second: str
    peak_memory_bytes: int
    model_file_bytes: int


class CostEvidence(TypedDict):
    """Cost evidence of protocol 10.3, measured by the CPU performance harness."""

    schema: Literal["ser.bench.cost-evidence/v1"]
    machine_class: str
    candidates: list[CostCandidate]
