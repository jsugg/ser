"""Runtime pipeline contracts for train/inference orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Literal

from ser.domain import EmotionSegment, TimelineEntry, TranscriptWord
from ser.profiles import ProfileName
from ser.runtime.schema import InferenceResult, UtteranceSchemaVersion

type SubtitleFormat = Literal["ass", "srt", "vtt"]


@dataclass(frozen=True)
class InferenceRequest:
    """Input contract for one inference execution."""

    file_path: str
    language: str
    save_transcript: bool = False
    include_transcript: bool = True
    subtitle_output_path: str | None = None
    subtitle_format: SubtitleFormat | None = None


@dataclass(frozen=True)
class InferenceExecution:
    """Output contract for one inference execution."""

    profile: ProfileName
    output_schema_version: str
    backend_id: str
    emotions: list[EmotionSegment]
    transcript: list[TranscriptWord]
    timeline: list[TimelineEntry]
    used_backend_path: bool = False
    timeline_csv_path: str | None = None
    subtitle_path: str | None = None
    detailed_result: InferenceResult | None = None
    phase_timings_seconds: dict[str, float] = field(default_factory=dict)


type BackendInferenceCallable = Callable[[InferenceRequest], InferenceResult]


type LanguageHint = Literal["en", "es", "pt"]
type AnalysisIsolation = Literal["worker", "inline"]
type ModelFormat = Literal["safe", "legacy-pickle"]
type LicenceClass = Literal[
    "open", "non-commercial", "research-only", "academic-only", "share-alike"
]


@dataclass(frozen=True)
class AnalysisTargets:
    """Performance goals for utterance analysis, measured by the benchmark harness.

    Analysis never enforces these; a slow call still returns its record. The
    defaults stand until measured otherwise (owner decision of 2026-11-28).
    """

    p95_real_time_factor: float = 0.5
    cold_start_s: float = 20.0
    steady_memory_bytes: int = 1_000_000_000


MAX_TIMEOUT_FLOOR_S: Final = 86_400.0
"""The largest per-call deadline floor, in seconds."""

MAX_TIMEOUT_PER_AUDIO_SECOND: Final = 86_400.0
"""The largest per-call deadline rate, in seconds per second of audio."""

MAX_WORKER_START_TIMEOUT_S: Final = 86_400.0
"""The largest ``worker_start_timeout_s``: one day, which every platform's waits accept."""


@dataclass(frozen=True)
class AnalysisConfig:
    """Limits that analysis enforces, and how the model process runs.

    Analysis is CPU-only; this is policy, not an option. In ``"worker"`` isolation
    the model runs in one persistent child process at ``worker_nice`` with at most
    ``max_threads`` native threads and no visible GPU, and ``analyze`` returns
    ``timeout`` no later than its deadline. ``"inline"`` runs in the caller's
    process and checks the deadline only between stages; it is for callers that
    isolate SER themselves. Inline never changes process-wide settings (priority,
    thread pools, environment): the caller owns its process, so ``max_threads`` and
    ``worker_nice`` apply in the worker only.
    In ``frame_mode="phrase"``, ``phrase_pause_hops`` consecutive silent 0.32 s hops close
    a phrase once it has at least ``phrase_min_active_hops`` active hops (or at
    ``phrase_max_hops`` active hops / utterance end). Each phrase is encoded and scored
    independently, and utterance probabilities and dimensions weight phrase frames by phrase
    duration before applying the reading policy.
    """

    min_duration_s: float = 0.3
    max_duration_s: float = 120.0
    timeout_floor_s: float = 10.0
    timeout_per_audio_second: float = 2.0
    silence_rms_dbfs: float = -60.0
    isolation: AnalysisIsolation = "worker"
    max_threads: int = 2
    worker_nice: int = 5
    worker_start_timeout_s: float = 60.0
    targets: AnalysisTargets = field(default_factory=AnalysisTargets)
    schema_version: UtteranceSchemaVersion = "ser.utterance/v2"
    frame_mode: Literal["window", "phrase"] = "window"
    phrase_pause_hops: int = 2
    phrase_min_active_hops: int = 4
    phrase_max_hops: int = 20


@dataclass(frozen=True)
class StreamConfig:
    """Limits and cadence for incremental ``ser.stream/v1`` analysis (ADR 0010).

    ``StreamingAnalyzer.load`` validates all fields and raises ``AnalysisUsageError`` on
    invalid values. ``isolation="inline"`` runs ORT inside the caller's process using
    ``max_threads`` intra-op threads and 1 inter-op thread on CPU only (zero double-IPC
    for already-isolated hosts such as ``ser_child.py``).

    In ``frame_mode="phrase"``, ``phrase_pause_hops`` consecutive silent hops close a
    phrase once it has at least ``phrase_min_active_hops`` active hops. A phrase also
    closes at ``phrase_max_hops`` active hops or at the end of the turn. The final
    verdict weights phrase probabilities and dimensions by phrase duration before
    applying the reading policy. Partial events keep using pooled features.
    """

    min_duration_s: float = 0.3
    max_duration_s: float = 120.0
    silence_rms_dbfs: float = -60.0
    emit_interval_hops: int = 2
    min_emit_hops: int = 2
    ema_dimensions_alpha: float = 0.4
    rolling_decay_tau_s: float | None = None
    max_concurrent_streams: int = 4
    isolation: Literal["inline"] = "inline"
    max_threads: int = 2
    frame_mode: Literal["hop", "phrase"] = "hop"
    phrase_pause_hops: int = 2
    phrase_min_active_hops: int = 4
    phrase_max_hops: int = 20


@dataclass(frozen=True)
class ModelIdentity:
    """Identity of the model an analyser loaded, as written into every record.

    ``model_sha256`` identifies the model. ``model_id`` is a label chosen by whoever
    built the model and is not promised unique; key stored results on the pair.
    """

    profile: ProfileName
    model_id: str
    model_sha256: str
    label_set_id: str
    labels: tuple[str, ...]


@dataclass(frozen=True)
class TrainingAudioForm:
    """Audio form a model was trained on, as recorded in its artifact."""

    sample_rate_hz: int
    channels: int
    canonical_conversion: bool


@dataclass(frozen=True)
class LicenceRecord:
    """Licence of one encoder or dataset that went into a model.

    ``name`` is the identifier an allow-list matches on, such as a catalogue
    dataset id. A safe artifact whose records leave any field empty does not load.
    """

    name: str
    licence: str
    licence_class: LicenceClass
    source: str


@dataclass(frozen=True)
class ModelProvenance:
    """Licence and origin record bound to the payload it describes.

    ``encoder`` is the pretrained encoder's licence, or ``"none"`` when the artifact
    states that no pretrained encoder was used; ``None`` means the artifact did not
    say. ``datasets`` lists every training dataset. A safe artifact with ``None``
    as ``encoder`` or no datasets is incomplete and does not load, so an inspected
    or loaded manifest never carries either. ``training_rows_sha256`` is the SHA-256
    of the training inventory the model was fitted on, when its training recorded one.
    """

    payload_sha256: str
    encoder: LicenceRecord | Literal["none"] | None
    datasets: tuple[LicenceRecord, ...]
    training_rows_sha256: str | None = None


@dataclass(frozen=True)
class ModelCalibration:
    """Calibration metadata recorded by a safe model artifact."""

    method: str
    temperature: float
    fitted_on: str
    n_samples: int
    pre_ece: float
    post_ece: float


@dataclass(frozen=True)
class ModelManifest:
    """What a verified model file is, readable before any analysis runs.

    ``baseline`` models (legacy pickles, or audio forms other than canonical) load
    only on explicit opt-in and carry a ``baseline:`` prefix in their ``model_id``.
    ``None`` policy fields mean the model declares no floor or proven language set.
    """

    identity: ModelIdentity
    artifact_format: ModelFormat
    training_audio: TrainingAudioForm | None
    provenance: ModelProvenance | None
    baseline: bool
    confidence_floor: float | None = None
    proven_language_set_id: str | None = None
    proven_languages: tuple[LanguageHint, ...] | None = None
    calibration: ModelCalibration | None = None
