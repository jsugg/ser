"""Model cards, training inventories and audit check A6 (protocol 6.1).

``--model`` and ``--comparator`` name a model card, never an artifact: the card binds the
artifact by SHA-256 and states what protocol 6.1 needs. Loading the artifact itself is
``observe.py``'s job; this module checks the card against the public ``ModelManifest``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.bundle import LoadedBundle, protocol_dataset_rule
from ser._internal.bench.contracts import (
    CALIBRATION_ROWS_NOT_RECORDED,
    LEGACY_LABEL_SET_ALIAS_PREFIX,
    LEGACY_LABEL_SET_PREFIX,
    SCHEMA_STAGED_TRAINING_INVENTORY,
    SCHEMA_TRAINING_INVENTORY,
    SYNTHETIC_DATASET_PREFIX,
    BundleDataset,
    ModelCard,
    ProvenanceLevel,
    ResultFlag,
    SchemaId,
    TrainingInventoryEntry,
)
from ser._internal.bench.errors import ModelCardError
from ser._internal.bench.identity import node_groups, speaker_groups
from ser.runtime.contracts import ModelManifest

_LEVEL_FLAG: dict[ProvenanceLevel, tuple[ResultFlag, ...]] = {
    "verified": (),
    "declared": ("provenance_declared",),
    "unknown": ("provenance_unknown",),
}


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
    artifact_training_rows_sha256: str | None = None
    """``training_rows_sha256`` of the artifact the card pins, as the public inspection
    path reports it; ``None`` when the artifact records none or was not inspected."""


@dataclass(frozen=True, slots=True)
class ProvenanceAssessment:
    """Result of A6 for one model against one bundle."""

    level: ProvenanceLevel
    test_overlap: frozenset[str]
    separation_unverified: frozenset[str]
    overlap_unverified: frozenset[str]
    qualifier: Literal["calibration_rows_not_recorded"] | None = None
    reason: str | None = None
    test_overlap_rows: int = 0

    def result_flags(self, dataset: str) -> tuple[ResultFlag, ...]:
        """Model flags on ``dataset``'s results, in code-point order."""
        flags: list[ResultFlag] = list(_LEVEL_FLAG[self.level])
        if dataset in self.test_overlap:
            flags.append("test_overlap")
        if dataset in self.separation_unverified:
            flags.append("separation_unverified")
        if dataset in self.overlap_unverified:
            flags.append("overlap_unverified")
        return tuple(sorted(flags))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _labels_digest(labels: Iterable[str]) -> str:
    """``<h>`` of the public loader's ``labels:<h>`` id of a legacy artifact's labels."""
    return _sha256(json.dumps(sorted(set(labels)), separators=(",", ":")).encode("utf-8"))


def _strictly_sorted(values: Sequence[str]) -> bool:
    return all(a < b for a, b in zip(values, values[1:], strict=False))


def _is_stage_name(value: str) -> bool:
    """The one lexical rule of a stage name, on the card and in the inventory alike."""
    return value != "" and not value.endswith("\n")


def _card_invalid(message: str) -> ModelCardError:
    return ModelCardError("model_card_invalid", message)


def _check_card_rules(card: ModelCard) -> None:
    provenance = card["provenance"]
    names = [stage["name"] for stage in provenance["stages"]]
    if not all(_is_stage_name(name) for name in names):
        raise _card_invalid("a stage name is empty or ends in a line feed")
    if len(set(names)) != len(names):
        raise _card_invalid("two stages have one name")
    for stage in provenance["stages"]:
        if not _strictly_sorted(stage["source_collections"]):
            raise _card_invalid("source_collections are not sorted and unique")
    if not _strictly_sorted(provenance["named"]):
        raise _card_invalid("named is not sorted and unique")
    label_set = card["label_set"]
    labels = label_set["labels"]
    if len(set(labels)) != len(labels):
        raise _card_invalid("label_set.labels has a duplicate")
    digest = _labels_digest(labels)
    if label_set["public_id"].startswith(LEGACY_LABEL_SET_PREFIX) and label_set["public_id"] != (
        LEGACY_LABEL_SET_PREFIX + digest
    ):
        raise _card_invalid("label_set.public_id is not the digest of its labels")
    if label_set["id"].startswith(LEGACY_LABEL_SET_ALIAS_PREFIX) and label_set["id"] != (
        f"{LEGACY_LABEL_SET_ALIAS_PREFIX}{digest}-{len(labels)}-v1"
    ):
        raise _card_invalid("label_set.id is not the alias of its labels")


def uses_staged_inventory(entries: Sequence[TrainingInventoryEntry]) -> bool:
    return bool(entries) and entries[0].get("schema") == SCHEMA_STAGED_TRAINING_INVENTORY


def read_training_inventory(data: bytes) -> tuple[TrainingInventoryEntry, ...]:
    """Read one inventory version, with the v2 marker included in its bound rows."""
    if data and not data.endswith(b"\n"):
        raise _card_invalid("the inventory does not end in a line feed")
    entries: list[TrainingInventoryEntry] = []
    version: SchemaId | None = None
    for line in data.split(b"\n")[:-1]:
        try:
            entry = canonical_json.loads_strict(line)
            schema: SchemaId = (
                SCHEMA_STAGED_TRAINING_INVENTORY
                if isinstance(entry, dict) and "schema" in entry
                else SCHEMA_TRAINING_INVENTORY
            )
            schemas.validate(schema, entry)
        except ValueError:
            raise _card_invalid("an inventory line is invalid") from None
        if version is not None and schema != version:
            raise _card_invalid("inventory schema versions are mixed")
        version = schema
        parsed = cast(TrainingInventoryEntry, entry)
        if not _is_stage_name(parsed["stage"]):
            raise _card_invalid("an inventory line has an invalid stage name")
        entries.append(parsed)
    return tuple(entries)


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
    try:
        card_bytes = path.read_bytes()
    except OSError:
        raise ModelCardError("model_card_required") from None
    try:
        document = canonical_json.loads_strict(card_bytes)
    except ValueError:
        raise ModelCardError("model_card_required") from None
    if not isinstance(document, dict) or document.get("schema") != "ser.bench.model-card/v1":
        raise ModelCardError("model_card_required")
    try:
        schemas.validate("ser.bench.model-card/v1", document)
    except ValueError:
        raise _card_invalid("the card breaks its schema") from None
    card = cast(ModelCard, document)
    _check_card_rules(card)
    reference = card["provenance"]["inventory"]
    inventory: tuple[TrainingInventoryEntry, ...] | None = None
    inventory_bytes: bytes | None = None
    inventory_sha256: str | None = None
    if reference is None:
        if inventory_path is not None:
            raise _card_invalid("an inventory was given for a card without one")
    else:
        source = path.parent / reference["path"] if inventory_path is None else inventory_path
        try:
            inventory_bytes = source.read_bytes()
        except OSError:
            raise _card_invalid("the inventory is missing") from None
        inventory_sha256 = _sha256(inventory_bytes)
        if inventory_sha256 != reference["sha256"]:
            raise _card_invalid("the inventory changed")
        names = frozenset(stage["name"] for stage in card["provenance"]["stages"])
        inventory = read_training_inventory(inventory_bytes)
        if any(entry["stage"] not in names for entry in inventory):
            raise _card_invalid("an inventory line names no stage of the card")
    return LoadedModelCard(
        card=card,
        card_bytes=card_bytes,
        card_sha256=_sha256(card_bytes),
        artifact_path=path.parent / card["artifact"]["path"],
        inventory=inventory,
        inventory_bytes=inventory_bytes,
        inventory_sha256=inventory_sha256,
    )


def inventory_rows_sha256(entries: Iterable[TrainingInventoryEntry]) -> str:
    """SHA-256 of ``entries`` serialised canonically in their order: ``dumps_line`` each.

    For a list fast training wrote, this is ``training_rows_sha256`` (ADR 0004); line
    ends and key order of the card's inventory file do not change it.
    """
    return _sha256(canonical_json.dumps_lines(entries))


def _staged_counts(card: LoadedModelCard, bundle: LoadedBundle) -> tuple[int, int]:
    """Number of unidentified and overlapping v2 inventory rows."""
    entries = card.inventory or ()
    if not uses_staged_inventory(entries):
        return 0, 0
    identified = {entry["sample_id"] for entry in bundle.identity_ledger if entry["kind"] == "row"}
    ledger_audio = {entry["sample_id"]: entry["audio_sha256"] for entry in bundle.split_ledger}
    test = [entry for entry in bundle.split_ledger if entry["split"] == "test"]
    test_ids = {entry["sample_id"] for entry in test}
    test_audio = {entry["audio_sha256"] for entry in test} - {None}
    unidentified = overlap = 0
    for entry in entries:
        sample_id, audio = entry["sample_id"], entry["audio_sha256"]
        unidentified += sample_id not in identified and audio is None
        overlap += (
            sample_id in test_ids
            or audio in test_audio
            or (sample_id is not None and ledger_audio.get(sample_id) in test_audio)
        )
    return unidentified, overlap


def _effective_level(
    card: LoadedModelCard, bundle: LoadedBundle, *, unidentified: int, overlap: int
) -> ProvenanceLevel:
    provenance = card.card["provenance"]
    if unidentified:
        return "unknown"
    entries = card.inventory
    if (
        provenance["level"] == "verified"
        and entries is not None
        and card.artifact_training_rows_sha256 is not None
        and inventory_rows_sha256(entries) == card.artifact_training_rows_sha256
    ):
        if uses_staged_inventory(entries):
            if not overlap:
                return "verified"
        else:
            rows = {
                entry["sample_id"] for entry in bundle.identity_ledger if entry["kind"] == "row"
            }
            if all(e["sample_id"] in rows and e["audio_sha256"] is None for e in entries):
                return "verified"
    if provenance["level"] == "unknown" or provenance["publisher_list"] is None:
        return "unknown"
    return "declared"


def effective_level(card: LoadedModelCard, bundle: LoadedBundle) -> ProvenanceLevel:
    """V2 requires artifact binding, a usable identity per row and no test row overlap."""
    unidentified, overlap = _staged_counts(card, bundle)
    return _effective_level(card, bundle, unidentified=unidentified, overlap=overlap)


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
    described = card.card
    identity = manifest.identity
    pairs: tuple[tuple[str, object, object], ...] = (
        ("artifact.sha256", identity.model_sha256, described["artifact"]["sha256"]),
        ("artifact.profile", identity.profile, described["artifact"]["profile"]),
        ("model_id", identity.model_id, described["model_id"]),
        ("label_set.public_id", identity.label_set_id, described["label_set"]["public_id"]),
        ("label_set.labels", list(identity.labels), list(described["label_set"]["labels"])),
        (
            "artifact.allow_legacy_baseline",
            manifest.baseline,
            described["artifact"]["allow_legacy_baseline"],
        ),
    )
    for field, reported, stated in pairs:
        if reported != stated:
            raise ModelCardError("model_mismatch", field)


def check_against_bundle(card: LoadedModelCard, bundle: LoadedBundle) -> None:
    """``label_set.id`` is a bundle label set with exactly the card's labels, or, for
    labels no bundle label set has, their alias ``labels-<h>-<k>-v1`` (decision 3).

    Raises:
        ModelCardError: ``model_card_invalid`` if ``label_set.id`` is a key of the
            manifest's ``label_sets`` and the labels differ, or it is no such key and
            either a bundle label set has the card's labels or the id is not their alias.
    """
    label_set = card.card["label_set"]
    labels = sorted(label_set["labels"])
    label_sets = bundle.manifest["label_sets"]
    expected = label_sets.get(label_set["id"])
    if expected is not None:
        if labels != sorted(expected):
            raise _card_invalid("label_set.id names a bundle label set with other labels")
        return
    if any(sorted(held) == labels for held in label_sets.values()):
        raise _card_invalid("label_set.id is not the bundle label set of its labels")
    alias = f"{LEGACY_LABEL_SET_ALIAS_PREFIX}{_labels_digest(labels)}-{len(labels)}-v1"
    if label_set["id"] != alias:
        raise _card_invalid("label_set.id is neither a bundle label set nor its labels' alias")


def legacy_fast_named() -> tuple[str, ...]:
    """Dataset ids protocol 6.1 states the legacy ``fast`` artifact was fitted on, sorted.

    A derived comparator card carries them in ``named``, so A6 sets ``test_overlap`` on
    those datasets' comparator results. Protocol 6.1: "The legacy ``fast`` artifact was
    trained on all 24 RAVDESS actors", true of the artifact ``run.default_comparator``
    pins (O-3).
    """
    return ("ravdess",)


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
    identity = manifest.identity
    if (
        manifest.artifact_format != "legacy-pickle"
        or not manifest.baseline
        or identity.profile != "fast"
    ):
        raise ModelCardError("comparator_invalid")
    labels = list(identity.labels)
    ordered = sorted(labels)
    alias = next(
        (key for key in sorted(label_sets) if list(label_sets[key]) == ordered),
        f"{LEGACY_LABEL_SET_ALIAS_PREFIX}{_labels_digest(labels)}-{len(labels)}-v1",
    )
    return {
        "schema": "ser.bench.model-card/v1",
        "model_id": identity.model_id,
        "artifact": {
            "path": artifact_path.name,
            "sha256": identity.model_sha256,
            "profile": "fast",
            "allow_legacy_baseline": True,
        },
        "label_set": {"id": alias, "public_id": identity.label_set_id, "labels": labels},
        "distribution": "public",
        "provenance": {
            "level": "unknown",
            "inventory": None,
            "publisher_list": None,
            "stages": [],
            "named": list(legacy_fast_named()),
            "calibrator_sha256": None,
        },
    }


def assess_provenance(
    card: LoadedModelCard,
    bundle: LoadedBundle,
    *,
    trained_revisions: Mapping[str, frozenset[str]] | None = None,
) -> ProvenanceAssessment:
    """A6: every known row of every stage checked against every test partition.

    ``level`` is ``effective_level(card, bundle)``. A known row is an inventory entry that
    resolves (protocol 6.1): a ``sample_id`` that is a row of the bundle's identity
    ledger, or audio given by ``audio_sha256``. V2 checks both identities when
    present. Unresolved entries do not stop the run, and the checks still run on
    the entries that resolve.

    ``test_overlap`` holds dataset ``d`` when any of:

    - a known ``sample_id`` is a ``test`` row of ``d``;
    - a known row's speaker group is the group of a ``test`` row of ``d``;
    - a known row's ``audio_sha256`` (the ledger's for a bundle row) is that of a
      ``test`` row of ``d``;
    - a ``named`` string equals ``d``, one of ``d``'s card ``source_collections``, or an
      identity node of a ``test`` row of ``d`` (``d:speaker:…``, ``d:session:…``,
      ``source:…``) or a node in that node's group (an alias of it), compared as exact
      strings;
    - a stage's ``source_collections`` holds ``d`` or one of ``d``'s card
      ``source_collections``, compared as exact strings.

    At ``level`` ``verified`` the last two do not apply to ``d`` when every known row of
    ``d`` is a ``train`` or ``dev`` row of the split ledger; a ``named`` identity node
    still applies.

    ``separation_unverified`` holds a test-only dataset ``d`` without speaker identity
    unless every one of these holds: the card has an inventory and none of its entries
    is unresolved; it lists at least one stage; every stage has ``all_rows_known`` true,
    at least one inventory entry and at least one source collection; no stage lists a
    source collection of ``d``'s card; and ``named`` holds neither ``d`` nor one of its
    source collections.
    ``all_rows_known`` is a claim: with no inventory, a stage without entries, or an
    unresolved entry (a training row that is not a known row, 6.1), it proves nothing.
    A known row the split ledger lacks (A2) counts as unresolved, since its audio digest
    is not known; its dataset and its identity-ledger speaker group still count.
    External inventory entries are known rows; a stage that has only external entries
    is still complete if ``all_rows_known`` is true, since every row of it is then
    listed.

    ``overlap_unverified`` holds test dataset ``d`` when the model's ``named``, stage
    source collections or inventory rows reach a dataset ``t`` that protocol section 3
    makes training-only (``bundle.protocol_dataset_rule(t).roles == {"training_only"}``,
    or a training-only dataset of the bundle) and sharing with ``d`` is not ruled out
    for every revision of ``t`` the model trained on. ``trained_revisions`` is the
    explicit evidence of those revisions: for each dataset it names, every revision the
    model trained on, as a dataset card's ``revision``. Without it, or with no revision
    for ``t``, the revision is unknown and every test dataset is flagged; a shared
    ``sample_id`` or ``audio_sha256`` shows a row of ``t``, never its revision, and a
    complete inventory does not identify it. The bundle's card rules sharing out only
    for the revision it gives, by its ``may_share``; any other revision has no card
    here, so every test dataset is flagged (protocol sections 3 and 6.1). A reached name
    that is no bundle dataset, source collection or identity node and that section 3
    does not list counts as such a ``t`` (``UNNAMED_SOURCE_IS_TRAINING_ONLY``).

    None of these stops a run (protocol 6, A6); a malformed card is refused earlier by
    ``load_model_card``.
    """
    described = card.card
    provenance = described["provenance"]
    stages = provenance["stages"]
    named = frozenset(provenance["named"])
    stage_collections = frozenset(c for stage in stages for c in stage["source_collections"])
    datasets = {entry["id"]: entry for entry in bundle.manifest["datasets"]}
    collections = {d: frozenset(c["source_collections"]) for d, c in bundle.cards.items()}
    ledger = {entry["sample_id"]: entry for entry in bundle.split_ledger}
    nodes = {
        entry["sample_id"]: frozenset(entry["nodes"])
        for entry in bundle.identity_ledger
        if entry["kind"] == "row"
    }
    test_datasets = frozenset(e["dataset"] for e in bundle.split_ledger if e["split"] == "test")

    entries = card.inventory or ()
    staged = uses_staged_inventory(entries)
    known = [e["sample_id"] for e in entries if e["sample_id"] in nodes]
    known_ids = frozenset(known)
    known_rows = [ledger[sample_id] for sample_id in known if sample_id in ledger]
    unledgered: dict[tuple[str, str], str | None] = {}
    if len(known_rows) < len(known):
        unledgered = {
            key: group
            for key, group in speaker_groups(bundle.identity_ledger).items()
            if key[1] in known_ids and key[1] not in ledger
        }
    unresolved = bool(unledgered) or any(
        e["sample_id"] not in nodes
        and (e["audio_sha256"] is None if staged else e["sample_id"] is not None)
        for e in entries
    )
    known_groups = frozenset(
        group
        for group in (*(row["speaker_group"] for row in known_rows), *unledgered.values())
        if group is not None
    )
    known_audio = frozenset(
        audio
        for audio in (
            *(row["audio_sha256"] for row in known_rows),
            *(e["audio_sha256"] for e in entries if staged or e["sample_id"] is None),
        )
        if audio is not None
    )

    def names(dataset: str) -> frozenset[str]:
        return frozenset({dataset}) | collections.get(dataset, frozenset())

    unidentified_count, overlap_count = _staged_counts(card, bundle)
    level = _effective_level(card, bundle, unidentified=unidentified_count, overlap=overlap_count)
    unledgered_datasets = frozenset(dataset for dataset, _ in unledgered)
    own_rows_only = frozenset(
        d
        for d in test_datasets
        if level == "verified"
        and card.inventory is not None
        and d not in unledgered_datasets
        and all(row["split"] in ("train", "dev") for row in known_rows if row["dataset"] == d)
    )
    test_overlap = {
        d
        for d in test_datasets - own_rows_only
        if not (named | stage_collections).isdisjoint(names(d))
    }
    # A name reaches a test row through the row's own nodes or an alias of one (5.2).
    group_of = node_groups(bundle.identity_ledger)
    named_groups = frozenset(group_of[name] for name in named if name in group_of)
    for row in bundle.split_ledger:
        if row["split"] == "test" and (
            row["sample_id"] in known_ids
            or row["speaker_group"] in known_groups
            or row["audio_sha256"] in known_audio
            or any(group_of[n] in named_groups for n in nodes.get(row["sample_id"], ()))
        ):
            test_overlap.add(row["dataset"])

    listed = {stage["name"]: 0 for stage in stages}
    for entry in entries:
        listed[entry["stage"]] += 1
    complete = (
        card.inventory is not None
        and not unresolved
        and bool(stages)
        and all(
            stage["all_rows_known"] and listed[stage["name"]] > 0 and stage["source_collections"]
            for stage in stages
        )
    )
    separation_unverified = frozenset(
        d
        for d, entry in datasets.items()
        if entry["role"] == "test_only"
        and not entry["speaker_identity"]
        and not (
            complete
            and stage_collections.isdisjoint(collections.get(d, frozenset()))
            and named.isdisjoint(names(d))
        )
    )

    reached = {d for d in datasets if not (named | stage_collections).isdisjoint(names(d))}
    reached |= {row["dataset"] for row in known_rows}
    reached |= {dataset for dataset, _ in unledgered}
    reached |= {
        row["dataset"]
        for row in bundle.split_ledger
        if row["audio_sha256"] in known_audio
        or not named.isdisjoint(nodes.get(row["sample_id"], frozenset()))
    }
    reached |= (named | stage_collections) - datasets.keys()
    evidence = trained_revisions or {}
    aliased = (e["nodes"] for e in bundle.identity_ledger if e["kind"] == "alias")
    bundle_names = frozenset().union(*collections.values(), *nodes.values(), *aliased)
    overlap_unverified: set[str] = set()
    for t in sorted(reached):
        unnamed = UNNAMED_SOURCE_IS_TRAINING_ONLY and t not in bundle_names
        if not _is_training_only(t, datasets.get(t), unnamed=unnamed):
            continue
        dataset_card = bundle.cards.get(t)
        shares = test_datasets
        if dataset_card is not None and evidence.get(t) == frozenset({dataset_card["revision"]}):
            shares = frozenset(share["dataset"] for share in dataset_card["may_share"])
        overlap_unverified |= test_datasets & shares
    return ProvenanceAssessment(
        level=level,
        test_overlap=frozenset(test_overlap),
        separation_unverified=separation_unverified,
        overlap_unverified=frozenset(overlap_unverified),
        qualifier=(
            CALIBRATION_ROWS_NOT_RECORDED
            if card.inventory is not None
            and not staged
            and all(e["stage"] == "fit" for e in entries)
            else None
        ),
        reason=(
            f"{unidentified_count} inventory row(s) lack a usable identity"
            if unidentified_count
            else None
        ),
        test_overlap_rows=overlap_count,
    )


UNNAMED_SOURCE_IS_TRAINING_ONLY: Final = True
"""A name the model card reaches that is no bundle dataset, source collection or
identity node, and no dataset protocol section 3 names, is treated as a training-only
entry of the source policy, which the harness does not read (protocol 3, 6.1)."""


def _is_training_only(dataset: str, entry: BundleDataset | None, *, unnamed: bool) -> bool:
    """Protocol section 3, or the bundle itself, makes ``dataset`` training-only; with
    ``unnamed``, so does a name protocol section 3 does not list."""
    if entry is not None and entry["role"] == "training_only":
        return True
    if dataset.startswith(SYNTHETIC_DATASET_PREFIX):
        return False
    rule = protocol_dataset_rule(dataset)
    if rule is None:
        return False
    return rule.roles == frozenset({"training_only"}) or (
        unnamed and entry is None and not rule.roles
    )
