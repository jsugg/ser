"""Fixture writers for legacy fast pickles and safe medium heads.

The legacy envelope is SER's private pickle format and has no public writer, so the
unit suite's writer builds it. The suite needs legacy files for what only they show:
the refusal without the baseline opt-in, a baseline's identity, conversion by
``ser models convert``, a classifier whose scoring blocks (executable code cannot be
data-only), and the legacy branch of loading, scoring and memory.

The model fixtures call these writers. Contract assertions load the artifacts through
the public API and CLI.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from sklearn.neural_network import MLPClassifier
from tests.suites.contract._onnx_graph import OnnxGraph
from tests.suites.contract._safe_model import (
    LIGHT_FEATURES,
    FixturePolicy,
    SafeModel,
    dimension,
    fit_classifier,
    fix_output,
    read_safe_model,
)

from ser.api import LicenceRecord, TrainingAudioForm

_DEFAULT_POLICY = FixturePolicy()


def write_legacy_model(
    path: Path,
    *,
    features: Sequence[str] = LIGHT_FEATURES,
    seed: int = 0,
    classifier_type: type[MLPClassifier] = MLPClassifier,
    known: bool = False,
) -> Path:
    """A legacy envelope like ``ser --train`` writes, for the given feature groups; with
    ``known``, its classifier scores every input as ``_safe_model.known_scores()``."""
    from tests.suites.unit.analysis._stand_ins import write_model

    written = write_model(
        path, feature_size=dimension(features), seed=seed, classifier_type=classifier_type
    )
    if known:
        envelope = pickle.loads(written.read_bytes())
        fix_output(envelope["model"])
        written.write_bytes(pickle.dumps(envelope, protocol=pickle.HIGHEST_PROTOCOL))
    return written


def write_medium_model(
    path: Path,
    graph: OnnxGraph,
    *,
    known: bool = False,
    policy: FixturePolicy = _DEFAULT_POLICY,
    encoder_layer_policy: str | None = None,
    encoder_model_id: str | None = None,
    runtime_kind: Literal["onnx-int8", "onnx-fastconformer-int8"] = "onnx-int8",
) -> SafeModel:
    """Pin the generated graph in the head, as the ONNX backend unit tests do."""
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.models.artifact_safe import EncoderRuntime, ReadingPolicy, encode_model
    from ser._internal.repr.hf_xlsr import PINNED_FILE_SHA256
    from ser._internal.repr.onnx_fastconformer import PINNED_FASTCONFORMER_SOURCE_SHA256

    encoder = encoder_model_id or default_profile_model_id("medium")
    repo, _, revision = encoder.partition("@")
    source_table = (
        PINNED_FASTCONFORMER_SOURCE_SHA256
        if runtime_kind == "onnx-fastconformer-int8"
        else PINNED_FILE_SHA256
    )
    classifier = fit_classifier(2048, seed=0, hidden=8, known=known)
    if not known:
        # The first pooled column is the mean absolute change between adjacent samples.
        classifier.coefs_[0].fill(0)
        classifier.intercepts_[0].fill(0)
        classifier.coefs_[1].fill(0)
        classifier.intercepts_[1].fill(-4)
        classifier.coefs_[0][0, 0] = 1
        for label, slope, bias in (("calm", -22, 6), ("happy", 0, 3), ("surprised", 12, -4)):
            index = classifier.classes_.tolist().index(label)
            classifier.coefs_[1][0, index] = slope
            classifier.intercepts_[1][index] = bias
    data = encode_model(
        classifier,
        model_id="contract-medium-stand-in",
        encoder_model_id=encoder,
        feature_version=1,
        frame_size_seconds=1.0,
        frame_stride_seconds=1.0,
        pooling_strategy="mean_std",
        training_audio=TrainingAudioForm(16_000, 1, True),
        datasets=(LicenceRecord("generated", "test", "non-commercial", "generated"),),
        training_rows_sha256=hashlib.sha256(b"generated training rows").hexdigest(),
        reading_policy=ReadingPolicy(
            policy.confidence_floor,
            None if policy.proven_languages is None else policy.proven_language_set_id,
            policy.proven_languages,
        ),
        encoder_runtime=EncoderRuntime(
            onnx_sha256=graph.sha256,
            onnx_size_bytes=graph.size_bytes,
            source_sha256=dict(source_table[(repo, revision)]),
            kind=runtime_kind,
        ),
        encoder_layer_policy=encoder_layer_policy,
    )
    manifest, payload = read_safe_model(data)
    path.write_bytes(data)
    return SafeModel(
        path, hashlib.sha256(data).hexdigest(), hashlib.sha256(payload).hexdigest(), manifest
    )


def graph_approval(graph: OnnxGraph) -> str:
    """Serialises the generated graph's pin for ``_probe/sitecustomize.py``."""
    from ser._internal.config.schema import default_profile_model_id

    repo, _, revision = default_profile_model_id("medium").partition("@")
    return json.dumps([repo, revision, graph.sha256, graph.size_bytes])


@contextmanager
def approved_graph(graph: OnnxGraph) -> Iterator[str]:
    """Pins the generated graph as the default Int8 graph in this process for the block.

    Yields the same approval as JSON for ``_probe/sitecustomize.py``, which applies it in the
    processes the suite starts; the pin table is read-only, so nothing there is edited in place.
    """
    from ser._internal.config.schema import default_profile_model_id
    from ser._internal.repr import onnx_xlsr

    repo, _, revision = default_profile_model_id("medium").partition("@")
    original = onnx_xlsr.PINNED_ONNX_GRAPHS
    approved = replace(original[(repo, revision)], sha256=graph.sha256, size_bytes=graph.size_bytes)
    onnx_xlsr.PINNED_ONNX_GRAPHS = MappingProxyType(  # type: ignore[misc]
        {**original, (repo, revision): approved}
    )
    try:
        yield graph_approval(graph)
    finally:
        onnx_xlsr.PINNED_ONNX_GRAPHS = original  # type: ignore[misc]
