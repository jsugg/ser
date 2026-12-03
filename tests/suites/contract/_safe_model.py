"""Writes and reads data-only ``fast`` model files as ADR 0004 specifies, without SER.

A file is ``SER-MODEL\\0``, the format version and the manifest length as big-endian
32-bit integers, the UTF-8 JSON manifest, the UTF-8 JSON weights payload, and the
SHA-256 of every preceding byte. The manifest binds the payload by its SHA-256.

The weights are those of a small multilayer perceptron fitted with scikit-learn on
seeded random vectors, the same recipe as the unit suite's legacy stand-ins, so a
safe stand-in and a legacy stand-in of one seed score alike.

ADR 0004 names the handcrafted feature groups but not their widths; the widths
below are the ones SER's reader checks a manifest's ``dimension`` against.

A model may declare a confidence floor and a proven-language set, each a manifest key
that the file names in ``required`` (ADR 0004).
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

MAGIC = b"SER-MODEL\0"
FORMAT_VERSION = 1
_HEADER = struct.Struct(">10sII")
FEATURE_WIDTHS: Mapping[str, int] = {
    "mfcc": 40,
    "chroma": 12,
    "mel": 128,
    "contrast": 7,
    "tonnetz": 6,
}
ALL_FEATURES: tuple[str, ...] = tuple(FEATURE_WIDTHS)
LIGHT_FEATURES: tuple[str, ...] = ("mfcc", "chroma", "mel", "contrast")
LABELS: tuple[str, ...] = (
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)
CANONICAL_AUDIO: Mapping[str, object] = {
    "sample_rate_hz": 16_000,
    "channels": 1,
    "canonical_conversion": True,
}
OPEN_DATASET: Mapping[str, str] = {
    "name": "stand-in-generated",
    "licence": "CC0-1.0",
    "licence_class": "open",
    "source": "generated",
}


@dataclass(frozen=True)
class SafeModel:
    path: Path
    sha256: str
    payload_sha256: str
    manifest: Mapping[str, object]


def dimension(features: Sequence[str]) -> int:
    return sum(FEATURE_WIDTHS[name] for name in features)


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _tensor(array: NDArray[np.float64]) -> dict[str, object]:
    data = np.ascontiguousarray(array, dtype="<f8").tobytes()
    return {
        "dtype": "float64",
        "shape": list(array.shape),
        "order": "C",
        "data": base64.b64encode(data).decode("ascii"),
    }


def known_scores() -> dict[str, float]:
    """The scores, by label, of every clip under a model written with ``known=True``."""
    return {label: (index + 1) / 36 for index, label in enumerate(LABELS)}


def fix_output(classifier: MLPClassifier) -> None:
    """Makes the classifier score every input as ``known_scores()``: its output layer
    ignores the hidden layer, and its bias is the logarithm of those scores."""
    classifier.coefs_[-1][:] = 0.0
    classifier.intercepts_[-1][:] = np.log([known_scores()[label] for label in LABELS])


def fit_classifier(width: int, seed: int, hidden: int, *, known: bool = False) -> MLPClassifier:
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(4 * len(LABELS), width))
    targets = [LABELS[index % len(LABELS)] for index in range(vectors.shape[0])]
    classifier = MLPClassifier(hidden_layer_sizes=(hidden,), max_iter=50, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(vectors, targets)
    assert tuple(classifier.classes_) == LABELS
    if known:
        fix_output(classifier)
    return classifier


@dataclass(frozen=True)
class FixturePolicy:
    confidence_floor: float | None = None
    proven_languages: tuple[Literal["en", "es", "pt"], ...] | None = None
    proven_language_set_id: str = "contract-set/v1"


def fitted_weights(
    features: Sequence[str], seed: int, hidden: int = 8, *, known: bool = False
) -> dict[str, object]:
    """The payload of a perceptron fitted on seeded random vectors, one class per label;
    with ``known``, one whose scores are ``known_scores()`` whatever the input."""
    classifier = fit_classifier(dimension(features), seed, hidden, known=known)
    return {
        "activation": classifier.activation,
        "output": classifier.out_activation_,
        "layers": [
            {"coefs": _tensor(coefs), "bias": _tensor(bias)}
            for coefs, bias in zip(classifier.coefs_, classifier.intercepts_, strict=True)
        ],
        "mean": None,
        "scale": None,
    }


def write_safe_model(
    path: Path,
    *,
    features: Sequence[str] = LIGHT_FEATURES,
    seed: int = 0,
    model_id: str = "contract-stand-in",
    datasets: Sequence[Mapping[str, str]] = (OPEN_DATASET,),
    training_audio: Mapping[str, object] | None = CANONICAL_AUDIO,
    hidden: int = 8,
    known: bool = False,
    confidence_floor: float | None = None,
    proven_languages: Sequence[str] | None = None,
    proven_language_set_id: str = "contract-set/v1",
) -> SafeModel:
    payload = _json(fitted_weights(features, seed, hidden, known=known))
    policy: dict[str, object] = {}
    if confidence_floor is not None:
        policy["confidence_floor"] = confidence_floor
    if proven_languages is not None:
        policy["proven_language_set"] = {
            "id": proven_language_set_id,
            "languages": list(proven_languages),
        }
    manifest: dict[str, object] = {
        **policy,
        "format_version": FORMAT_VERSION,
        "required": list(policy),
        "profile": "fast",
        "model_id": f"{model_id}-{seed}",
        "label_set_id": "labels:" + hashlib.sha256(_json(sorted(LABELS))).hexdigest(),
        "labels": list(LABELS),
        "features": {
            "set": "handcrafted",
            "version": 1,
            "dimension": dimension(features),
            "enabled": list(features),
            "frame_size_seconds": 3.0,
            "frame_stride_seconds": 1.0,
            "pooling_strategy": "mean",
            "training_audio": None if training_audio is None else dict(training_audio),
        },
        "provenance": {
            "encoder": "none",
            "datasets": [dict(record) for record in datasets],
            "split_ledger_digest": None,
            "ser_version": None,
            "created_at": "2026-01-01T00:00:00+00:00",
        },
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    encoded = _json(manifest)
    body = _HEADER.pack(MAGIC, FORMAT_VERSION, len(encoded)) + encoded + payload
    data = body + hashlib.sha256(body).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return SafeModel(
        path, hashlib.sha256(data).hexdigest(), hashlib.sha256(payload).hexdigest(), manifest
    )


def read_safe_model(data: bytes) -> tuple[dict[str, object], bytes]:
    """The manifest and the payload of a file in this format, after checking both digests."""
    magic, version, size = _HEADER.unpack_from(data)
    assert (magic, version) == (MAGIC, FORMAT_VERSION)
    body, trailer = data[:-32], data[-32:]
    assert hashlib.sha256(body).digest() == trailer
    manifest = json.loads(body[_HEADER.size : _HEADER.size + size])
    payload = body[_HEADER.size + size :]
    assert manifest["payload_sha256"] == hashlib.sha256(payload).hexdigest()
    return manifest, payload
