"""Model cards, training inventories and audit check A6 (protocol 6.1).

``--model`` and ``--comparator`` name a model card, never an artifact: the card binds the
artifact by SHA-256 and states what protocol 6.1 needs. Loading the artifact itself is
``observe.py``'s job; this module checks the card against the public ``ModelManifest``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ser._internal.bench.bundle import LoadedBundle
from ser._internal.bench.contracts import (
    ModelCard,
    ProvenanceLevel,
    ResultFlag,
    TrainingInventoryEntry,
)
from ser._internal.bench.errors import NOT_IMPLEMENTED
from ser.runtime.contracts import ModelManifest


@dataclass(frozen=True, slots=True)
class LoadedModelCard:
    card: ModelCard
    card_bytes: bytes
    card_sha256: str
    artifact_path: Path
    """``artifact.path`` resolved against the card's directory."""
    inventory: tuple[TrainingInventoryEntry, ...] | None
    inventory_bytes: bytes | None
    inventory_sha256: str | None


@dataclass(frozen=True, slots=True)
class ProvenanceAssessment:
    """Result of A6 for one model against one bundle."""

    level: ProvenanceLevel
    test_overlap: frozenset[str]
    separation_unverified: frozenset[str]
    overlap_unverified: frozenset[str]

    def result_flags(self, dataset: str) -> tuple[ResultFlag, ...]:
        """Model flags on ``dataset``'s results, in code-point order."""
        raise NotImplementedError(NOT_IMPLEMENTED)


def load_model_card(path: Path) -> LoadedModelCard:
    """Reads a card and its inventory, checking both schemas and the inventory digest.

    Raises:
        ModelCardError: ``model_card_required`` if ``path`` is not a JSON document with
            ``"schema": "ser.bench.model-card/v1"`` (an artifact passed directly);
            ``model_card_invalid`` for a schema violation, a missing or changed
            inventory, or ``level == "verified"`` without an inventory;
            ``provenance_unverifiable`` for ``level == "verified"`` while the public
            ``ModelManifest`` cannot show the inventory is bound to the artifact.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_against_manifest(card: LoadedModelCard, manifest: ModelManifest) -> None:
    """The artifact the analyser verified is the one the card describes.

    Raises:
        ModelCardError: ``model_mismatch`` if SHA-256, profile, ``label_set_id`` or
            labels (in order) differ.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def assess_provenance(card: LoadedModelCard, bundle: LoadedBundle) -> ProvenanceAssessment:
    """A6: every known row of every stage checked against every test partition.

    A known row is an inventory entry: a bundle ``sample_id``, or an external file's
    ``audio_sha256``. ``test_overlap`` is set by the four conditions of protocol 6.1;
    ``separation_unverified`` and ``overlap_unverified`` as 6.1 states them, with the
    source collections and ``may_share`` lists of the dataset cards.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LoadedModelCard",
    "ProvenanceAssessment",
    "assess_provenance",
    "check_against_manifest",
    "load_model_card",
]
