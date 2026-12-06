"""Build a benchmark model card from a verified safe artifact."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from ser._internal.analysis.artifact import read_model_file
from ser._internal.bench import canonical_json, schemas
from ser._internal.bench.contracts import (
    CALIBRATION_ROWS_NOT_RECORDED,
    REFERENCE_LABEL_SET_ID,
    REFERENCE_LABELS,
    TrainingInventoryEntry,
)
from ser._internal.bench.errors import BenchError, ModelCardError, OutputExistsError
from ser._internal.bench.observe import refuse_reading_policy
from ser._internal.bench.provenance import (
    load_model_card,
    read_training_inventory,
    uses_staged_inventory,
)
from ser._internal.models.artifact_safe import verify_artifact
from ser.api import AnalysisError, UtteranceAnalyzer
from ser.config import reload_settings
from ser.profiles import ProfileName


def make_model_card(
    model_path: Path,
    out_path: Path,
    *,
    inventory_path: Path | None = None,
    card_id: str | None = None,
    notes: str | None = None,
    profile: ProfileName | None = None,
    force: bool = False,
) -> None:
    model_path = model_path.resolve()
    out_path = out_path.resolve()
    try:
        artifact_rel = model_path.relative_to(out_path.parent).as_posix()
    except ValueError:
        raise ModelCardError(
            "model_card_invalid", "the model must be within the output card directory"
        ) from None
    try:
        data = read_model_file(model_path)
        verified = verify_artifact(data)
    except (AnalysisError, ValueError):
        raise ModelCardError("comparator_invalid") from None
    if profile is not None and profile != verified.profile:
        raise ModelCardError("model_mismatch", "artifact.profile")
    try:
        manifest = UtteranceAnalyzer.inspect_model(
            profile=verified.profile,
            model_path=model_path,
            settings=reload_settings(),
            expected_sha256=hashlib.sha256(data).hexdigest(),
        )
    except AnalysisError:
        raise ModelCardError("comparator_invalid") from None
    refuse_reading_policy(manifest)
    if manifest.artifact_format != "safe" or manifest.provenance is None:
        raise ModelCardError("comparator_invalid")
    entries: tuple[TrainingInventoryEntry, ...] = ()
    if inventory_path is None:
        inventory_ref = None
        level = "unknown"
    else:
        inventory_path = inventory_path.resolve()
        try:
            inventory_rel = inventory_path.relative_to(out_path.parent).as_posix()
        except ValueError:
            raise ModelCardError(
                "model_card_invalid", "the inventory must be within the output card directory"
            ) from None
        try:
            inventory_data = inventory_path.read_bytes()
        except OSError:
            raise ModelCardError("model_card_invalid", "training inventory is unreadable") from None
        digest = hashlib.sha256(inventory_data).hexdigest()
        if (
            manifest.provenance.training_rows_sha256 is None
            or digest != manifest.provenance.training_rows_sha256
        ):
            raise ModelCardError(
                "model_card_invalid",
                "training inventory digest does not match model training_rows_sha256",
            )
        entries = read_training_inventory(inventory_data)
        inventory_ref = {"path": inventory_rel, "sha256": digest}
        level = "verified" if entries else "unknown"

    labels = list(manifest.identity.labels)
    labels_hash = hashlib.sha256(
        json.dumps(sorted(set(labels)), separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    public_id = manifest.identity.label_set_id
    label_id = (
        REFERENCE_LABEL_SET_ID
        if sorted(labels) == sorted(REFERENCE_LABELS)
        else f"labels-{labels_hash}-{len(labels)}-v1"
    )
    staged = uses_staged_inventory(entries)
    stages = sorted({entry["stage"] for entry in entries}) if staged else ["fit"]
    provenance: dict[str, object] = {
        "level": level,
        "inventory": inventory_ref,
        "publisher_list": None,
        "stages": (
            [
                {"name": stage, "source_collections": [], "all_rows_known": staged}
                for stage in stages
            ]
            if entries
            else []
        ),
        "named": sorted({record.name for record in manifest.provenance.datasets}),
        "calibrator_sha256": None,
    }
    if entries and not staged:
        provenance["qualifier"] = CALIBRATION_ROWS_NOT_RECORDED
    model_slug = (
        re.sub(r"[^a-z0-9]+", "-", manifest.identity.model_id.lower()).strip("-") or "model"
    )
    identifier = (
        card_id if card_id is not None else f"{model_slug}-{manifest.identity.model_sha256[:8]}"
    )
    artifact: dict[str, object] = {
        "path": artifact_rel,
        "sha256": manifest.identity.model_sha256,
        "profile": manifest.identity.profile,
        "allow_legacy_baseline": False,
    }
    if verified.encoder_runtime is not None:
        artifact["encoder_runtime"] = {
            "kind": verified.encoder_runtime.kind,
            "onnx_sha256": verified.encoder_runtime.onnx_sha256,
            "onnx_size_bytes": verified.encoder_runtime.onnx_size_bytes,
        }
    if manifest.identity.profile != "fast" and manifest.calibration is not None:
        calibration = manifest.calibration
        artifact["calibration"] = {
            "method": calibration.method,
            "fitted_on": calibration.fitted_on,
            "n_samples": calibration.n_samples,
            "temperature": canonical_json.format_probability(calibration.temperature),
            "pre_ece": canonical_json.format_probability(calibration.pre_ece or 0.0),
            "post_ece": canonical_json.format_probability(calibration.post_ece or 0.0),
        }
    card = {
        "schema": "ser.bench.model-card/v1",
        "model_id": manifest.identity.model_id,
        "card_id": identifier,
        **({"notes": notes} if notes is not None else {}),
        "artifact": artifact,
        "label_set": {"id": label_id, "public_id": public_id, "labels": labels},
        "distribution": "private",
        "provenance": provenance,
    }
    try:
        schemas.validate("ser.bench.model-card/v1", card)
    except schemas.SchemaValidationError as error:
        raise ModelCardError("model_card_invalid", str(error)) from None

    temporary: Path | None = None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists() and not force:
            raise OutputExistsError()
        fd, temporary_name = tempfile.mkstemp(prefix=f".{out_path.name}.", dir=out_path.parent)
        temporary = Path(temporary_name)
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_json.dumps_document(card))
            stream.flush()
            os.fsync(stream.fileno())
        load_model_card(temporary, inventory_path=inventory_path if inventory_ref else None)
        if force:
            os.replace(temporary, out_path)
        else:
            try:
                os.link(temporary, out_path)
            except FileExistsError:
                raise OutputExistsError() from None
            temporary.unlink()
    except OutputExistsError:
        raise
    except OSError:
        raise BenchError("output_unwritable") from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


__all__ = ["make_model_card"]
