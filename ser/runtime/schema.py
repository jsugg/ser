"""Versioned runtime inference schema and compatibility adapters."""

from dataclasses import dataclass
from typing import Final, Literal, NotRequired, TypedDict

from ser.domain import EmotionSegment

OUTPUT_SCHEMA_VERSION = "v1"
ARTIFACT_SCHEMA_VERSION = "v2"


@dataclass(frozen=True)
class FramePrediction:
    """One frame-level inference prediction."""

    start_seconds: float
    end_seconds: float
    emotion: str
    confidence: float
    probabilities: dict[str, float] | None


@dataclass(frozen=True)
class SegmentPrediction:
    """Merged segment-level inference prediction."""

    emotion: str
    start_seconds: float
    end_seconds: float
    confidence: float
    probabilities: dict[str, float] | None = None


@dataclass(frozen=True)
class InferenceResult:
    """Full inference payload with frame and segment predictions."""

    schema_version: str
    segments: list[SegmentPrediction]
    frames: list[FramePrediction]


def to_legacy_emotion_segments(result: InferenceResult) -> list[EmotionSegment]:
    """Converts detailed inference output to legacy emotion segments."""
    return [
        EmotionSegment(
            emotion=segment.emotion,
            start_seconds=segment.start_seconds,
            end_seconds=segment.end_seconds,
        )
        for segment in result.segments
    ]


UTTERANCE_SCHEMA_VERSION: Final = "ser.utterance/v2"
UTTERANCE_SCHEMA_VERSION_V3: Final = "ser.utterance/v3"
STREAM_SCHEMA_VERSION: Final = "ser.stream/v1"

type UtteranceSchemaVersion = Literal["ser.utterance/v2", "ser.utterance/v3"]
type StreamPartialStatus = Literal[
    "ok",
    "too_short",
    "too_long",
    "silent",
    "low_confidence",
    "language_unproven",
    "model_error",
]

_NO_READING_STATUSES = ("low_confidence", "language_unproven")

type UtteranceStatus = Literal[
    "ok",
    "too_short",
    "too_long",
    "silent",
    "unreadable",
    "timeout",
    "model_error",
    "low_confidence",
    "language_unproven",
]


class UtteranceFrame(TypedDict):
    """Label probabilities for one model window inside an utterance."""

    start_s: float
    end_s: float
    labels: dict[str, float]


class UtteranceAudio(TypedDict):
    """Facts about the analysed input; ``None`` when the input could not be decoded."""

    duration_s: float | None
    input_sample_rate_hz: int | None


class UtteranceTiming(TypedDict):
    """Wall-clock milliseconds spent per stage; excluded from determinism."""

    features: int
    predict: int


class UnacceptedModelOutput(TypedDict):
    """Validated model scores withheld from the verdict."""

    scores: dict[str, float]
    confidence: float
    language: Literal["en", "es", "pt"] | None


class UtteranceRecord(TypedDict):
    """One ``ser.utterance/v2`` analysis record (see docs/adr/0001-utterance-analysis.md).

    Every status other than ``"ok"`` carries ``None`` in ``labels``, ``top_label``,
    ``confidence`` and ``frames``. Only the two policy rejections carry
    ``unaccepted_model_output``.
    """

    schema_version: Literal["ser.utterance/v2"]
    ser_version: str
    model_id: str
    model_sha256: str
    label_set_id: str
    labels: dict[str, float] | None
    top_label: str | None
    confidence: float | None
    frames: list[UtteranceFrame] | None
    dimensions: None
    audio: UtteranceAudio
    status: UtteranceStatus
    timing_ms: UtteranceTiming
    confidence_floor: float | None
    proven_language_set_id: str | None
    unaccepted_model_output: NotRequired[UnacceptedModelOutput]


class UtteranceDimensions(TypedDict):
    """Continuous valence, arousal and dominance readings bounded in ``[-1.0, 1.0]``."""

    valence: float
    arousal: float
    dominance: float


class UtteranceUncertainty(TypedDict):
    """Natural-log entropy (nats) and top-2 margin computed from calibrated ``labels``."""

    entropy: float
    normalized_entropy: float
    top2_margin: float


class UtteranceFrameV3(TypedDict):
    """Label probabilities and nullable VAD dimensions for one model window in ``v3``."""

    start_s: float
    end_s: float
    labels: dict[str, float]
    dimensions: UtteranceDimensions | None


class UnacceptedModelOutputV3(TypedDict):
    """Validated ``v3`` model scores and nullable dimensions withheld from the verdict."""

    scores: dict[str, float]
    confidence: float
    language: Literal["en", "es", "pt"] | None
    dimensions: UtteranceDimensions | None


class UtteranceRecordV3(TypedDict):
    """One ``ser.utterance/v3`` analysis record (see docs/adr/0001-utterance-analysis.md).

    Every status other than ``"ok"`` carries ``None`` in ``labels``, ``top_label``,
    ``confidence``, ``frames``, ``dimensions`` and ``uncertainty``. Only the two policy
    rejections carry ``unaccepted_model_output``.
    """

    schema_version: Literal["ser.utterance/v3"]
    ser_version: str
    model_id: str
    model_sha256: str
    label_set_id: str
    labels: dict[str, float] | None
    top_label: str | None
    confidence: float | None
    frames: list[UtteranceFrameV3] | None
    dimensions: UtteranceDimensions | None
    uncertainty: UtteranceUncertainty | None
    audio: UtteranceAudio
    status: UtteranceStatus
    timing_ms: UtteranceTiming
    confidence_floor: float | None
    proven_language_set_id: str | None
    unaccepted_model_output: NotRequired[UnacceptedModelOutputV3]


class StreamPartialEvent(TypedDict):
    """One incremental ``ser.stream/v1`` partial observation during an active turn.

    Every status other than ``"ok"`` carries ``None`` in ``labels``, ``top_label``,
    ``confidence``, ``dimensions``, ``uncertainty``, and ``ema_dimensions``. Only the two
    policy rejections (``"low_confidence"`` and ``"language_unproven"``) carry
    ``unaccepted_model_output``.
    """

    schema_version: Literal["ser.stream/v1"]
    kind: Literal["partial"]
    is_final: Literal[False]
    seq: int
    elapsed_s: float
    hops_processed: int
    model_id: str
    model_sha256: str
    label_set_id: str
    status: StreamPartialStatus
    labels: dict[str, float] | None
    top_label: str | None
    confidence: float | None
    dimensions: UtteranceDimensions | None
    uncertainty: UtteranceUncertainty | None
    ema_dimensions: UtteranceDimensions | None
    confidence_floor: float | None
    proven_language_set_id: str | None
    unaccepted_model_output: NotRequired[UnacceptedModelOutputV3]


class StreamFinalEvent(TypedDict):
    """Terminal ``ser.stream/v1`` event wrapping an unmodified ``ser.utterance/v3`` record."""

    schema_version: Literal["ser.stream/v1"]
    kind: Literal["final"]
    is_final: Literal[True]
    elapsed_s: float
    hops_processed: int
    timing_ms: UtteranceTiming
    record: UtteranceRecordV3


type StreamEvent = StreamPartialEvent | StreamFinalEvent
