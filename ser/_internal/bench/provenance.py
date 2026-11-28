"""Model cards, training inventories and audit check A6 (protocol 6.1).

``--model`` and ``--comparator`` name a model card, never an artifact: the card binds the
artifact by SHA-256 and states what protocol 6.1 needs. Loading the artifact itself is
``observe.py``'s job; this module checks the card against the public ``ModelManifest``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def load_model_card(path: Path, *, inventory_path: Path | None = None) -> LoadedModelCard:
    """Reads a card and its inventory, checking both schemas and the inventory digest.

    ``provenance.inventory.path`` resolves against the card's directory unless
    ``inventory_path`` is given: replay passes ``inputs/<role>-inventory.jsonl`` there and
    checks it against the card's ``inventory.sha256``, leaving the card bytes unchanged.

    Beyond the schema the card must satisfy:

    - ``provenance.stages`` names are unique; every ``source_collections`` list and
      ``named`` are sorted by code point without duplicates;
    - every inventory entry's ``stage`` is the name of a card stage;
    - if ``label_set.public_id`` starts with ``labels:`` it equals ``labels:`` plus the
      SHA-256 of ``json.dumps(sorted(set(labels)), separators=(",", ":"))`` encoded as
      UTF-8, which is what the public loader reports for a legacy artifact;
    - if ``label_set.id`` starts with ``labels-`` it is ``labels-<h>-<k>-v1`` with ``h``
      that same SHA-256 and ``k`` the number of labels (``LEGACY_LABEL_SET_ALIAS_PREFIX``);
    - ``label_set.labels`` has no duplicate and is in the artifact's own order (the
      order of ``ModelManifest.identity.labels``).

    A card's ``level`` is its claim; the effective level is ``effective_level``. A
    ``verified`` claim is never refused for want of artifact binding (decision 3).

    Raises:
        ModelCardError: ``model_card_required`` if ``path`` is not a JSON document with
            ``"schema": "ser.bench.model-card/v1"`` (an artifact passed directly);
            ``model_card_invalid`` for a schema violation, a rule above, or a missing or
            changed inventory.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def effective_level(card: ModelCard) -> ProvenanceLevel:
    """The level the harness reports and selection uses (protocol 6.1, decision 3).

    ``verified`` needs an inventory digest recorded in the artifact's own metadata, and
    the public ``ModelManifest`` exposes none, so no card is ``verified`` yet: a card
    claiming ``verified`` or ``declared`` is ``declared`` if ``publisher_list`` is set and
    ``unknown`` otherwise; a card claiming ``unknown`` is ``unknown``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_against_manifest(card: LoadedModelCard, manifest: ModelManifest) -> None:
    """The artifact the analyser verified is the one the card describes.

    Compared: ``manifest.identity.model_sha256`` with ``artifact.sha256``,
    ``identity.profile`` with ``artifact.profile``, ``identity.model_id`` with
    ``model_id``, ``identity.label_set_id`` with ``label_set.public_id`` and
    ``identity.labels`` with ``label_set.labels`` in order, and ``manifest.baseline``
    with ``artifact.allow_legacy_baseline``. A baseline's ``model_id`` is the loader's
    ``baseline:<name>@<sha256>`` and a legacy artifact's ``label_set_id`` is its
    ``labels:<sha256>``, so a card for one carries those strings verbatim.

    Raises:
        ModelCardError: ``model_mismatch`` naming the first field that differs.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def check_against_bundle(card: LoadedModelCard, bundle: LoadedBundle) -> None:
    """A card whose ``label_set.id`` is a bundle label set has exactly those labels.

    Raises:
        ModelCardError: ``model_card_invalid`` if ``label_set.id`` is a key of the
            manifest's ``label_sets`` and the labels differ.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def legacy_fast_named() -> tuple[str, ...]:
    """Dataset ids protocol 6.1 states the legacy ``fast`` artifact was fitted on, sorted.

    A derived comparator card carries them in ``named``, so A6 sets ``test_overlap`` on
    those datasets' comparator results.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def derive_comparator_card(
    manifest: ModelManifest, artifact_path: Path, label_sets: Mapping[str, Sequence[str]]
) -> ModelCard:
    """The card of the installed legacy ``fast`` artifact when ``--comparator`` is omitted.

    ``manifest`` comes from ``UtteranceAnalyzer.inspect_model(profile="fast",
    allow_legacy_baseline=True, settings=...)``; it must have ``artifact_format ==
    "legacy-pickle"``, ``baseline`` true and profile ``fast``. The card has
    ``model_id``, ``label_set.public_id`` and ``label_set.labels`` from the manifest;
    ``label_set.id`` is the first key of ``label_sets`` in code-point order whose labels
    equal ``sorted(manifest.identity.labels)``, else ``labels-<h>-<k>-v1`` where
    ``labels:<h>`` is the SHA-256 id of those labels (the manifest's ``label_set_id``
    for a legacy artifact) and ``k`` their count: never ``public_id`` itself, which no
    ``label_set.id`` pattern accepts; ``artifact`` is ``{path: <file name of
    artifact_path>, sha256: model_sha256, profile: "fast", allow_legacy_baseline:
    true}``; ``distribution`` ``public``; provenance ``level`` ``unknown``, no
    inventory, no publisher list, no stages, ``named`` equal to ``legacy_fast_named()``,
    ``calibrator_sha256`` null. The run writes it to ``inputs/comparator-card.json``
    with ``canonical_json.dumps_document``; replay reads that copy like any card.

    Raises:
        ModelCardError: ``comparator_invalid`` if the manifest breaks the rules above.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


def assess_provenance(card: LoadedModelCard, bundle: LoadedBundle) -> ProvenanceAssessment:
    """A6: every known row of every stage checked against every test partition.

    ``level`` is ``effective_level(card.card)``. A known row is an inventory entry that
    resolves (protocol 6.1): a ``sample_id`` that is a row of the bundle's identity
    ledger, or an external file given by ``audio_sha256``. An entry whose ``sample_id``
    is not a bundle row is unresolved: it is no known row, it is not refused and does
    not stop the run, and every check below still runs on the entries that resolve. An
    inventory may mix all three; external entries never remove a check on bundle
    entries.

    ``test_overlap`` holds dataset ``d`` when any of:

    - a known ``sample_id`` is a ``test`` row of ``d``;
    - a known row's speaker group is the group of a ``test`` row of ``d``;
    - a known row's ``audio_sha256`` (the ledger's for a bundle row) is that of a
      ``test`` row of ``d``;
    - a ``named`` string equals ``d``, one of ``d``'s card ``source_collections``, or an
      identity node of a ``test`` row of ``d`` (``d:speaker:…``, ``d:session:…``,
      ``source:…``), compared as exact strings.

    ``separation_unverified`` holds a test-only dataset ``d`` without speaker identity
    unless every one of these holds: the card has an inventory and none of its entries
    is unresolved; every stage has ``all_rows_known`` true, at least one inventory entry
    and at least one source collection; no stage lists a source collection of ``d``'s
    card; and ``named`` holds neither ``d`` nor one of its source collections.
    ``all_rows_known`` is a claim: with no inventory, a stage without entries, or an
    unresolved entry (a training row that is not a known row, 6.1), it proves nothing.
    External inventory entries are known rows; a stage that has only external entries
    is still complete if ``all_rows_known`` is true, since every row of it is then
    listed.

    ``overlap_unverified`` holds test dataset ``d`` when the model's ``named``, stage
    source collections or inventory rows reach a dataset ``t`` that protocol section 3
    makes training-only (``bundle.protocol_dataset_rule(t).roles == {"training_only"}``,
    or a training-only dataset of the bundle) and either ``t`` has no card in the bundle
    or ``t``'s card lists ``d`` in ``may_share``.

    None of these stops a run (protocol 6, A6); a malformed card is refused earlier by
    ``load_model_card``.
    """
    raise NotImplementedError(NOT_IMPLEMENTED)


__all__ = [
    "LoadedModelCard",
    "ProvenanceAssessment",
    "assess_provenance",
    "check_against_bundle",
    "check_against_manifest",
    "derive_comparator_card",
    "effective_level",
    "legacy_fast_named",
    "load_model_card",
]
