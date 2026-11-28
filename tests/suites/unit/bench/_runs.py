"""Model cards, archived run directories and a scripted observer for the run-level tests."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from tests.suites.unit.bench import _synthetic_bundle as synth

from ser._internal.bench.contracts import CallOptions, PredictionRow
from ser._internal.bench.observe import Observer
from ser._internal.bench.provenance import LoadedModelCard

CODE = {
    "clean_tree": True,
    "commit": "0123456789abcdef0123456789abcdef01234567",
    "numpy_version": "1.26.4",
    "python_version": "3.12.0",
    "ser_version": "0.0.0",
}
PLATFORM = "Linux-x86_64"
CONFIGURATION_FILES = {
    "fast@16k": "predictions/fast-16k.jsonl",
    "fast@native": "predictions/fast-native.jsonl",
    "model": "predictions/model.jsonl",
}


def model_card(
    model_id: str,
    artifact: bytes,
    *,
    profile: str = "medium",
    level: str = "declared",
    inventory: bytes | None = None,
    named: Sequence[str] = (),
    stages: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "artifact": {
            "allow_legacy_baseline": profile == "fast",
            "path": f"{model_id}.ser",
            "profile": profile,
            "sha256": synth.sha256_hex(artifact),
        },
        "distribution": "private",
        "label_set": {"id": "synth-4-v1", "labels": synth.SYNTH_LABELS},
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
            "publisher_list": {
                "quote": "Generated tones only.",
                "url": f"https://example.invalid/{model_id}",
            },
            "stages": list(stages)
            or [{"all_rows_known": True, "name": "fit", "source_collections": ["synth-external"]}],
        },
        "schema": "ser.bench.model-card/v1",
    }


def write_model(
    directory: Path,
    model_id: str,
    *,
    inventory: Sequence[Mapping[str, Any]] | None = None,
    **card: Any,
) -> Path:
    """Writes ``<model_id>.ser`` (opaque bytes), its card and optional inventory; returns the card path."""
    directory.mkdir(parents=True, exist_ok=True)
    artifact = f"synthetic artifact {model_id}".encode()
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


def _probabilities(sample_id: str, configuration: str) -> dict[str, str]:
    digest = hashlib.sha256(f"{configuration}:{sample_id}".encode()).digest()
    top = synth.SYNTH_LABELS[digest[0] % len(synth.SYNTH_LABELS)]
    return {label: "0.55" if label == top else "0.15" for label in synth.SYNTH_LABELS}


def scripted_row(dataset: str, sample_id: str, configuration: str) -> PredictionRow:
    """Deterministic observation; the first synth-beta row raises in every configuration."""
    if sample_id == "synth-beta:a/clip-1.wav":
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
        probabilities=_probabilities(sample_id, configuration),
    )


class ScriptedObserver:
    def __init__(self, card: LoadedModelCard) -> None:
        self._configuration = "model" if card.card["artifact"]["profile"] != "fast" else "fast"

    def observe(
        self, dataset: str, sample_id: str, samples: NDArray[np.float32], sample_rate_hz: int
    ) -> PredictionRow:
        assert samples.dtype == np.float32
        return scripted_row(dataset, sample_id, self._configuration)


@contextmanager
def scripted_observer(card: LoadedModelCard, call: CallOptions) -> Iterator[Observer]:
    yield ScriptedObserver(card)


def scored_rows(bundle: synth.WrittenBundle) -> list[synth.Row]:
    return [r for r in bundle.rows if r.split == "test"]


def write_run_dir(bundle: synth.WrittenBundle, run_dir: Path) -> None:
    """An archived run as ``ser bench run`` would leave it, minus its report files."""
    manifest = bundle.manifest
    files: dict[str, bytes] = {}
    cards = {}
    for role, model_id, profile in (
        ("model", "synth-candidate", "medium"),
        ("comparator", "synth-fast", "fast"),
    ):
        artifact = f"synthetic artifact {model_id}".encode()
        card = model_card(model_id, artifact, profile=profile)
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
            },
            "rows": len(rows),
            "schema": "ser.bench.predictions/v1",
            "split_ledger_sha256": bundle.split_ledger_sha256,
            "timeout_seconds": 120,
        }
        key = "model" if configuration == "model" else "fast"
        files[name] = synth.dumps_line(header) + b"".join(
            synth.dumps_line(scripted_row(r.dataset, r.sample_id, key)) for r in rows
        )
    roles = {
        "inputs/comparator-card.json": "comparator_card",
        "inputs/model-card.json": "model_card",
    }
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
            "decoder": manifest["preprocessing"]["decoder"],
            "platform": PLATFORM,
            "resampler": {
                k: manifest["preprocessing"]["resampler"][k]
                for k in ("components", "name", "version")
            },
        },
        "files": [
            {"name": name, "role": roles.get(name, "predictions"), "sha256": synth.sha256_hex(data)}
            for name, data in sorted(files.items())
        ],
        "observation_code": CODE,
        "protocol": synth.PROTOCOL,
        "schema": "ser.bench.replay-manifest/v1",
        "split_seed": 17,
    }
    files["replay.json"] = synth.dumps_document(replay)
    for name, data in files.items():
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def tree(root: Path) -> dict[str, bytes]:
    """Relative POSIX path to bytes of every file under ``root``."""
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
