"""The 20-row toy example of protocol section 12, as data and expected values."""

from __future__ import annotations

import json
from fractions import Fraction

LABELS = ("angry", "happy", "neutral")
LABEL_SET_ID = "toy-3-v1"
FAILED_SAMPLE_ID = "toy-s1-04"

# sample_id, speaker, true label, (p_angry, p_happy, p_neutral) or None for the failed row.
ROWS: tuple[tuple[str, str, str, tuple[str, str, str] | None], ...] = (
    ("toy-s1-01", "S1", "angry", ("0.95", "0.03", "0.02")),
    ("toy-s1-02", "S1", "angry", ("0.3", "0.6", "0.1")),
    ("toy-s1-03", "S1", "happy", ("0.03", "0.95", "0.02")),
    ("toy-s1-04", "S1", "happy", None),
    ("toy-s1-05", "S1", "neutral", ("0.1", "0.1", "0.8")),
    ("toy-s2-01", "S2", "angry", ("0.9", "0.05", "0.05")),
    ("toy-s2-02", "S2", "angry", ("0.3", "0.2", "0.5")),
    ("toy-s2-03", "S2", "happy", ("0.1", "0.8", "0.1")),
    ("toy-s2-04", "S2", "neutral", ("0.05", "0.05", "0.9")),
    ("toy-s2-05", "S2", "neutral", ("0.8", "0.1", "0.1")),
    ("toy-s3-01", "S3", "angry", ("0.9", "0.05", "0.05")),
    ("toy-s3-02", "S3", "angry", ("0.8", "0.1", "0.1")),
    ("toy-s3-03", "S3", "happy", ("0.05", "0.9", "0.05")),
    ("toy-s3-04", "S3", "happy", ("0.6", "0.3", "0.1")),
    ("toy-s3-05", "S3", "neutral", ("0.2", "0.2", "0.6")),
    ("toy-s4-01", "S4", "angry", ("0.8", "0.1", "0.1")),
    ("toy-s4-02", "S4", "angry", ("0.6", "0.2", "0.2")),
    ("toy-s4-03", "S4", "happy", ("0.2", "0.6", "0.2")),
    ("toy-s4-04", "S4", "neutral", ("0.1", "0.4", "0.5")),
    ("toy-s4-05", "S4", "neutral", ("0.3", "0.5", "0.2")),
)

# 12.1: predicted label, confidence and ECE bin of each valid row.
PREDICTED = {
    "toy-s1-01": ("angry", Fraction("0.95"), 10),
    "toy-s1-02": ("happy", Fraction("0.6"), 7),
    "toy-s1-03": ("happy", Fraction("0.95"), 10),
    "toy-s1-05": ("neutral", Fraction("0.8"), 9),
    "toy-s2-01": ("angry", Fraction("0.9"), 10),
    "toy-s2-02": ("neutral", Fraction("0.5"), 6),
    "toy-s2-03": ("happy", Fraction("0.8"), 9),
    "toy-s2-04": ("neutral", Fraction("0.9"), 10),
    "toy-s2-05": ("angry", Fraction("0.8"), 9),
    "toy-s3-01": ("angry", Fraction("0.9"), 10),
    "toy-s3-02": ("angry", Fraction("0.8"), 9),
    "toy-s3-03": ("happy", Fraction("0.9"), 10),
    "toy-s3-04": ("angry", Fraction("0.6"), 7),
    "toy-s3-05": ("neutral", Fraction("0.6"), 7),
    "toy-s4-01": ("angry", Fraction("0.8"), 9),
    "toy-s4-02": ("angry", Fraction("0.6"), 7),
    "toy-s4-03": ("happy", Fraction("0.6"), 7),
    "toy-s4-04": ("neutral", Fraction("0.5"), 6),
    "toy-s4-05": ("happy", Fraction("0.5"), 6),
}

SPEAKERS = ("S1", "S2", "S3", "S4")
SUPPORTS = {"angry": 8, "happy": 6, "neutral": 6}

# 12.2, rows = true label, columns = angry, happy, neutral, no_prediction.
CONFUSION = ((6, 1, 1, 0), (1, 4, 0, 1), (1, 1, 4, 0))
RECALL = {"angry": Fraction(3, 4), "happy": Fraction(2, 3), "neutral": Fraction(2, 3)}
PRECISION = {"angry": Fraction(3, 4), "happy": Fraction(2, 3), "neutral": Fraction(4, 5)}
F1 = {"angry": Fraction(3, 4), "happy": Fraction(2, 3), "neutral": Fraction(8, 11)}
UAR = Fraction(25, 36)
MACRO_F1 = Fraction(283, 396)
ACCURACY = Fraction(7, 10)
COVERAGE = Fraction(19, 20)
N_ROWS = 20
N_FAILED = 1
N_SPEAKERS = 4

# 12.3: bin -> (count, correct, mean confidence); bins 1-5 and 8 are empty.
BINS = {
    6: (3, 1, Fraction(1, 2)),
    7: (5, 3, Fraction(3, 5)),
    9: (5, 4, Fraction(4, 5)),
    10: (6, 6, Fraction(11, 12)),
}
ECE = Fraction(1, 19)

# 12.4
PI = {"angry": Fraction(2, 5), "happy": Fraction(3, 10), "neutral": Fraction(3, 10)}
CHANCE_UAR = Fraction(1, 3)
CHANCE_ACCURACY = Fraction(1, 3)
CHANCE_F1 = {"angry": Fraction(4, 11), "happy": Fraction(6, 19), "neutral": Fraction(6, 19)}
CHANCE_MACRO_F1 = Fraction(208, 627)
MAJORITY_LABEL = "angry"
MAJORITY_UAR = Fraction(1, 3)
MAJORITY_MACRO_F1 = Fraction(4, 21)
MAJORITY_ACCURACY = Fraction(2, 5)
MAJORITY_ECE = Fraction(3, 5)
MAJORITY_COVERAGE = Fraction(1)

# 12.5
SEED = 4825966949488780857
HAND_DRAW = ("S3", "S1", "S3", "S4")
HAND_DRAW_RECALL = {"angry": Fraction(7, 8), "happy": Fraction(4, 7), "neutral": Fraction(4, 5)}
HAND_DRAW_UAR = Fraction(629, 840)
H_LOWER = Fraction(249975, 1000)
H_UPPER = Fraction(9749025, 1000)

# 12.6
LEDGER_BYTES = 3232
LEDGER_SHA256 = "ec120a9d63135996aaf48d7004f3fe11de24b64f7548441d181869fec9d7b66b"
FIRST_LEDGER_LINE = (
    '{"audio_sha256":"a01","dataset":"toy","label":"angry","language":"und",'
    '"reason":"test_only_dataset","sample_id":"toy-s1-01","speaker_group":"S1","split":"test"}\n'
)
SPLIT_ORDER = ("S4", "S1", "S3", "S2")
SPLIT_HASHES = {
    "S4": "94224a5175afef0035cd0b975d7f578cfbfc489da720a8cfcb282fdcc2e259d0",
    "S1": "96dbb426009a568fc27e7d37753f631da7f82ac04c5e18fa2c1121c6084d81bc",
    "S3": "d66010bcb09984b3f15b485da5f5ed0450e36d8223bebf5d3569b08efdcf9390",
    "S2": "e55ebc1b6bc1648a8d228c442d5939cccaef95eb08465f20f4b8f5d38387fc15",
}


def ledger_entries() -> list[dict[str, str]]:
    return [
        {
            "audio_sha256": f"a{i:02d}",
            "dataset": "toy",
            "label": label,
            "language": "und",
            "reason": "test_only_dataset",
            "sample_id": sample_id,
            "speaker_group": speaker,
            "split": "test",
        }
        for i, (sample_id, speaker, label, _) in enumerate(ROWS, start=1)
    ]


def prediction_rows() -> list[dict[str, object]]:
    """``ser.bench.predictions/v1`` rows of the model's observations."""
    return [
        {
            "dataset": "toy",
            "error": "AnalysisModelError" if p is None else None,
            "outcome": "raised" if p is None else "returned",
            "probabilities": None if p is None else dict(zip(LABELS, p, strict=True)),
            "sample_id": sample_id,
            "status": None if p is None else "ok",
        }
        for sample_id, _, _, p in ROWS
    ]


def dumps_line(obj: object) -> bytes:
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
