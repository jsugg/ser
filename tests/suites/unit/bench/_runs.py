"""Model cards, archived run directories and scripted observers for the run-level tests."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tests.suites.unit.bench import _synthetic_bundle as synth

import ser
import ser._internal.bench
from ser._internal.bench.contracts import CallOptions, CodeVersion, PredictionRow
from ser._internal.bench.observe import Observer
from ser._internal.bench.provenance import LoadedModelCard
from ser.config import AppConfig

CODE: CodeVersion = {
    "clean_tree": True,
    "commit": "0123456789abcdef0123456789abcdef01234567",
    "numpy_version": np.__version__,
    "python_version": "3.12.0",
    "ser_version": ser.__version__,
}
"""Replay refuses another numpy or SER version, so the archives record the installed ones."""
PLATFORM = "Linux-x86_64"
CONFIGURATION_FILES = {
    "fast@16k": "predictions/fast-16k.jsonl",
    "fast@native": "predictions/fast-native.jsonl",
    "model": "predictions/model.jsonl",
}
FAILING_SAMPLE_ID = "synth-beta:a/clip-1.wav"


def scoring_code_sha256() -> str:
    """Decision 7's identity of the installed bench package, computed independently."""
    package = Path(ser._internal.bench.__file__).parent
    files = sorted(
        p.relative_to(package).as_posix()
        for p in package.rglob("*")
        if p.is_file() and p.suffix in (".py", ".json")
    )
    lines = "".join(f"{synth.sha256_hex((package / f).read_bytes())} {f}\n" for f in files)
    return synth.sha256_hex(lines.encode())


def committed(plan: Path) -> Callable[[str, Path], bytes | None]:
    """A ``CommittedFileReader`` in which ``plan``, as it is now, is committed at ``CODE``."""
    data = plan.read_bytes()

    def reader(commit: str, path: Path) -> bytes | None:
        return data if (commit, path) == (CODE["commit"], plan) else None

    return reader


def model_card(
    model_id: str,
    artifact: bytes,
    *,
    profile: str = "medium",
    level: str = "declared",
    inventory: bytes | None = None,
    named: Sequence[str] = (),
    stages: Sequence[Mapping[str, Any]] = (),
    label_set_id: str = "synth-4-v1",
    labels: Sequence[str] = synth.SYNTH_LABELS,
    publisher_list: bool = True,
) -> dict[str, Any]:
    return {
        "artifact": {
            "allow_legacy_baseline": profile == "fast",
            "path": f"{model_id}.ser",
            "profile": profile,
            "sha256": synth.sha256_hex(artifact),
        },
        "distribution": "private",
        "label_set": {"id": label_set_id, "labels": list(labels), "public_id": label_set_id},
        "model_id": model_id,
        "provenance": {
            "calibrator_sha256": None,
            "inventory": (
                None
                if inventory is None
                else {"path": f"{model_id}.inventory.jsonl", "sha256": synth.sha256_hex(inventory)}
            ),
            "level": level,
            "named": list(named),
            "publisher_list": (
                {"quote": "Generated tones only.", "url": f"https://example.invalid/{model_id}"}
                if publisher_list
                else None
            ),
            "stages": list(stages)
            or [{"all_rows_known": True, "name": "fit", "source_collections": ["synth-external"]}],
        },
        "schema": "ser.bench.model-card/v1",
    }


def artifact_bytes(model_id: str) -> bytes:
    return f"synthetic artifact {model_id}".encode()


def write_model(
    directory: Path,
    model_id: str,
    *,
    inventory: Sequence[Mapping[str, Any]] | None = None,
    **card: Any,
) -> Path:
    """Writes ``<model_id>.ser`` (opaque bytes), its card and optional inventory; returns the card path."""
    directory.mkdir(parents=True, exist_ok=True)
    artifact = artifact_bytes(model_id)
    (directory / f"{model_id}.ser").write_bytes(artifact)
    inventory_bytes = None
    if inventory is not None:
        inventory_bytes = b"".join(synth.dumps_line(e) for e in inventory)
        (directory / f"{model_id}.inventory.jsonl").write_bytes(inventory_bytes)
    path = directory / f"{model_id}.card.json"
    path.write_bytes(
        synth.dumps_document(model_card(model_id, artifact, inventory=inventory_bytes, **card))
    )
    return path


def separating_inventory(bundle: synth.WrittenBundle) -> list[dict[str, Any]]:
    """Every ``synth-alpha`` train row, stage ``fit``: known rows that leave test alone."""
    return [
        {"audio_sha256": None, "sample_id": r.sample_id, "stage": "fit"}
        for r in bundle.rows
        if r.dataset == "synth-alpha" and r.split == "train"
    ]


SEPARATING_STAGES = [
    {"all_rows_known": True, "name": "fit", "source_collections": ["synth-alpha-studio"]}
]


def _probabilities(sample_id: str, configuration: str, labels: Sequence[str]) -> dict[str, str]:
    digest = hashlib.sha256(f"{configuration}:{sample_id}".encode()).digest()
    if len(labels) == 1:
        return {labels[0]: "1.0"}
    top = labels[digest[0] % len(labels)]
    rest = repr(round(0.45 / (len(labels) - 1), 6))
    return {label: "0.55" if label == top else rest for label in labels}


def scripted_row(
    dataset: str,
    sample_id: str,
    configuration: str,
    labels: Sequence[str] = synth.SYNTH_LABELS,
) -> PredictionRow:
    """Deterministic observation; ``FAILING_SAMPLE_ID`` raises in every configuration."""
    if sample_id == FAILING_SAMPLE_ID:
        return PredictionRow(
            dataset=dataset,
            sample_id=sample_id,
            outcome="raised",
            status=None,
            error="AnalysisModelError",
            probabilities=None,
        )
    return PredictionRow(
        dataset=dataset,
        sample_id=sample_id,
        outcome="returned",
        status="ok",
        error=None,
        probabilities=_probabilities(sample_id, configuration, labels),
    )


class ScriptedObserver:
    def __init__(self, card: LoadedModelCard) -> None:
        self._configuration = "model" if card.card["artifact"]["profile"] != "fast" else "fast"
        self._labels = card.card["label_set"]["labels"]

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        assert samples.dtype == np.float32
        return scripted_row(dataset, sample_id, self._configuration, self._labels)


@contextmanager
def scripted_observer(
    card: LoadedModelCard, call: CallOptions, settings: AppConfig
) -> Iterator[Observer]:
    yield ScriptedObserver(card)


@dataclass
class Call:
    """One ``observe`` call as the observer received it."""

    observer: int
    dataset: str
    sample_id: str
    samples: NDArray[np.float32]
    sample_rate_hz: int


@dataclass
class RecordingFactory:
    """An ``ObserverFactory`` that records every open and call, then answers like ``inner``.

    ``refuse_rates`` makes the ``fast@native`` observer (the third opened) answer status
    ``unreadable`` for those rates, as a public call that cannot take them would;
    ``probe_status`` makes it answer every probe with that status instead.
    """

    respond: Callable[[LoadedModelCard, str, str], PredictionRow] = field(
        default=lambda card, dataset, sample_id: scripted_row(
            dataset,
            sample_id,
            "model" if card.card["artifact"]["profile"] != "fast" else "fast",
            card.card["label_set"]["labels"],
        )
    )
    refuse_rates: frozenset[int] = frozenset()
    probe_status: str | None = None
    opened: list[tuple[str, CallOptions, AppConfig]] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)

    @contextmanager
    def __call__(
        self, card: LoadedModelCard, call: CallOptions, settings: AppConfig
    ) -> Iterator[Observer]:
        self.opened.append((card.card["model_id"], call, settings))
        yield _Recording(self, len(self.opened) - 1, card)

    def calls_of(self, observer: int) -> list[Call]:
        return [c for c in self.calls if c.observer == observer]


@dataclass
class _Recording:
    factory: RecordingFactory
    index: int
    card: LoadedModelCard

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        self.factory.calls.append(Call(self.index, dataset, sample_id, samples, sample_rate_hz))
        status = None
        if self.index == 2 and dataset == "probe" and self.factory.probe_status is not None:
            status = self.factory.probe_status
        elif self.index == 2 and sample_rate_hz in self.factory.refuse_rates:
            status = "unreadable"
        if status is not None:
            return PredictionRow(
                dataset=dataset,
                sample_id=sample_id,
                outcome="returned",
                status=status,  # type: ignore[typeddict-item]
                error=None,
                probabilities=None,
            )
        return self.factory.respond(self.card, dataset, sample_id)


def scored_rows(bundle: synth.WrittenBundle) -> list[synth.Row]:
    return [r for r in bundle.rows if r.split == "test" and r.label is not None]


def perfect(true_labels: Mapping[str, str]) -> Callable[[LoadedModelCard, str, str], PredictionRow]:
    """Probability 1 on the true label for the model, on ``angry`` for the comparator."""

    def respond(card: LoadedModelCard, dataset: str, sample_id: str) -> PredictionRow:
        labels = card.card["label_set"]["labels"]
        top = "angry" if card.card["artifact"]["profile"] == "fast" else true_labels[sample_id]
        return PredictionRow(
            dataset=dataset,
            sample_id=sample_id,
            outcome="returned",
            status="ok",
            error=None,
            probabilities={label: "1.0" if label == top else "0.0" for label in labels},
        )

    return respond


def write_run_dir(
    bundle: synth.WrittenBundle,
    run_dir: Path,
    *,
    model_labels: Sequence[str] = synth.SYNTH_LABELS,
    model_label_set_id: str = "synth-4-v1",
    inventories: bool = False,
) -> None:
    """An archived run as ``ser bench run`` would leave it, minus its report files.

    With ``inventories`` both cards bind an inventory under its original name, while the
    run keeps the copy as ``inputs/<role>-inventory.jsonl`` (decision 7).
    """
    manifest = bundle.manifest
    files: dict[str, bytes] = {}
    cards = {}
    roles = {
        "inputs/comparator-card.json": "comparator_card",
        "inputs/model-card.json": "model_card",
    }
    for role, model_id, profile in (
        ("model", "synth-candidate", "medium"),
        ("comparator", "synth-fast", "fast"),
    ):
        labels = model_labels if role == "model" else synth.SYNTH_LABELS
        label_set_id = model_label_set_id if role == "model" else "synth-4-v1"
        inventory = None
        if inventories:
            inventory = b"".join(synth.dumps_line(e) for e in separating_inventory(bundle))
            files[f"inputs/{role}-inventory.jsonl"] = inventory
            roles[f"inputs/{role}-inventory.jsonl"] = f"{role}_inventory"
        card = model_card(
            model_id,
            artifact_bytes(model_id),
            profile=profile,
            inventory=inventory,
            label_set_id=label_set_id,
            labels=labels,
        )
        cards[role] = card
        files[f"inputs/{role}-card.json"] = synth.dumps_document(card)
    for configuration, name in CONFIGURATION_FILES.items():
        card = cards["model" if configuration == "model" else "comparator"]
        rows = scored_rows(bundle)
        header = {
            "bundle_id": manifest["bundle_id"],
            "call": synth.CALL,
            "code": CODE,
            "configuration": configuration,
            "input_rate": "native" if configuration == "fast@native" else "16k",
            "manifest_sha256": bundle.manifest_sha256,
            "model": {
                "artifact_sha256": card["artifact"]["sha256"],
                "label_set_id": card["label_set"]["id"],
                "labels": card["label_set"]["labels"],
                "model_id": card["model_id"],
                "profile": card["artifact"]["profile"],
                "public_label_set_id": card["label_set"]["public_id"],
            },
            "rows": len(rows),
            "schema": "ser.bench.predictions/v1",
            "split_ledger_sha256": bundle.split_ledger_sha256,
            "timeout_seconds": 120,
        }
        key = "model" if configuration == "model" else "fast"
        files[name] = synth.dumps_line(header) + b"".join(
            synth.dumps_line(scripted_row(r.dataset, r.sample_id, key, card["label_set"]["labels"]))
            for r in rows
        )
    files["replay.json"] = replay_manifest(bundle, files, roles)
    for name, data in files.items():
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def replay_manifest(
    bundle: synth.WrittenBundle, files: Mapping[str, bytes], roles: Mapping[str, str]
) -> bytes:
    """``replay.json`` binding ``files`` (every name but ``replay.json`` and reports)."""
    manifest = bundle.manifest
    bound = {n: d for n, d in files.items() if n not in ("replay.json", "report.json", "report.md")}
    replay = {
        "bootstrap_resamples": 10000,
        "bundle": {
            "dataset_cards": {d["id"]: d["card_sha256"] for d in manifest["datasets"]},
            "id": manifest["bundle_id"],
            "identity_ledger_sha256": bundle.identity_ledger_sha256,
            "manifest_sha256": bundle.manifest_sha256,
            "rows_sha256": manifest["rows_sha256"],
            "split_ledger_sha256": bundle.split_ledger_sha256,
        },
        "environment": {
            "decoder": {
                k: manifest["preprocessing"]["decoder"][k]
                for k in ("components", "name", "version")
            },
            "platform": PLATFORM,
            "resampler": {
                k: manifest["preprocessing"]["resampler"][k]
                for k in ("components", "name", "version")
            },
        },
        "files": [
            {"name": name, "role": roles.get(name, "predictions"), "sha256": synth.sha256_hex(data)}
            for name, data in sorted(bound.items())
        ],
        "observation_code": CODE,
        "protocol": synth.PROTOCOL,
        "schema": "ser.bench.replay-manifest/v1",
        "scoring_code_sha256": scoring_code_sha256(),
        "split_seed": 17,
    }
    return synth.dumps_document(replay)


def rebind(run_dir: Path, bundle: synth.WrittenBundle) -> None:
    """Rewrites ``run_dir/replay.json`` for the files now in ``run_dir``: a consistent forgery."""
    files = {
        p.relative_to(run_dir).as_posix(): p.read_bytes()
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    }
    roles = {
        "inputs/comparator-card.json": "comparator_card",
        "inputs/comparator-inventory.jsonl": "comparator_inventory",
        "inputs/model-card.json": "model_card",
        "inputs/model-inventory.jsonl": "model_inventory",
        "inputs/own-recordings.json": "own_recordings",
        "inputs/selection-plan.json": "selection_plan",
    }
    (run_dir / "replay.json").write_bytes(replay_manifest(bundle, files, roles))


def tree(root: Path) -> dict[str, bytes]:
    """Relative POSIX path to bytes of every file under ``root``."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
