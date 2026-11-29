"""Model inspection, reading policy declaration and explicit trusted migration from legacy pickle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import fields
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from ser._internal.analysis.artifact import read_model_file
from ser._internal.analysis.errors import AnalysisError
from ser._internal.models.artifact_safe import (
    MAGIC,
    ConversionProvenance,
    ReadingPolicy,
    declare_reading_policy,
    encode_model,
    read_conversion_provenance,
    read_reading_policy,
    verify_artifact,
)
from ser._internal.utils.feature_version import feature_version_from_revision

_TRUST_WARNING = "Conversion unpickles and can execute code. Only convert files you trust."
_SET_POLICY = (
    "Write a copy of a verified safe model that declares the reading policy in a JSON file:"
    " confidence_floor, proven_language_set or both. The weights, labels, features and"
    " provenance are copied unchanged, and the copy has a new SHA-256. A model that already"
    " declares a policy is refused unless --replace-policy is given; the copy then declares"
    " exactly the file's policy, so a key absent from the file is absent from the copy."
    " Nothing is unpickled: convert a legacy pickle with `ser models convert` first."
)


def _enabled_features(dimension: int | None) -> tuple[str, ...] | None:
    from ser._internal.repr.handcrafted import HandcraftedBackend
    from ser.config import FeatureFlags

    names = tuple(field.name for field in fields(FeatureFlags))
    for combination in product((False, True), repeat=len(names)):
        flags = dict(zip(names, combination, strict=True))
        if HandcraftedBackend(feature_flags=FeatureFlags(**flags)).feature_dim == dimension:
            return tuple(name for name in names if flags[name])
    return None


def destination_taken(destination: Path) -> bool:
    """Whether conversion refuses the destination: any entry, a dangling link too."""
    try:
        destination.lstat()
    except FileNotFoundError:
        return False
    return True


def _convert(source: Path, destination: Path, provenance: Path | None) -> None:
    if source.resolve() == destination.resolve():
        raise ValueError("The source and destination must be different files.")
    if destination_taken(destination):
        raise ValueError("The destination already exists.")
    metadata = _read_provenance(provenance) if provenance is not None else ConversionProvenance()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "model"
        with staged.open("xb") as stream:
            stream.write(_encode_legacy(read_model_file(source), metadata))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(staged, destination)


def _read_provenance(path: Path) -> ConversionProvenance:
    try:
        return read_conversion_provenance(read_model_file(path))
    except AnalysisError:
        raise ValueError("The provenance file could not be read.") from None
    except ValueError as err:
        raise ValueError(f"Invalid provenance file. {err}") from None


def _encode_legacy(data: bytes, provenance: ConversionProvenance) -> bytes:
    from ser._internal.analysis.legacy import load_legacy

    try:
        loaded, version_mismatch = load_legacy(data)
    except MemoryError:
        raise
    except Exception as err:
        raise ValueError("Could not read the trusted legacy model envelope.") from err
    metadata = loaded.artifact_metadata
    if metadata is None or metadata["profile"] != "fast" or metadata["backend_id"] != "handcrafted":
        raise ValueError("Only fast handcrafted legacy SER model envelopes can be converted.")
    if version_mismatch:
        print(
            "Legacy model was saved with a different scikit-learn version; "
            "check prediction parity with the original environment.",
            file=sys.stderr,
        )
    revision = metadata.get("model_revision")
    model_id = revision if isinstance(revision, str) else "fast-handcrafted"
    split = metadata.get("split_ledger_digest")
    created = metadata.get("created_at_utc")
    if loaded.expected_feature_size != getattr(loaded.model, "n_features_in_", None):
        raise ValueError("Legacy model feature dimensions disagree.")
    return encode_model(
        loaded.model,
        model_id=model_id,
        enabled_features=_enabled_features(loaded.expected_feature_size),
        feature_version=feature_version_from_revision(revision),
        frame_size_seconds=cast(float, metadata["frame_size_seconds"]),
        frame_stride_seconds=cast(float, metadata["frame_stride_seconds"]),
        pooling_strategy=cast(str, metadata["pooling_strategy"]),
        training_audio=provenance.training_audio,
        datasets=provenance.datasets,
        reading_policy=provenance.reading_policy,
        split_ledger_digest=split if isinstance(split, str) else None,
        created_at=created if isinstance(created, str) else None,
    )


def _same_file(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _set_policy(
    source: Path, destination: Path, policy_path: Path, *, replace: bool, overwrite: bool
) -> dict[str, str]:
    if source.resolve() == destination.resolve() or _same_file(source, destination):
        raise ValueError("The input and output must be different files.")
    if destination_taken(destination) and not overwrite:
        raise ValueError("The output already exists. Pass --overwrite to replace it.")
    policy = _read_policy(policy_path)
    data = read_model_file(source)
    if not data.startswith(MAGIC):
        raise ValueError(
            "The input is not a safe model file. Convert a trusted legacy pickle with"
            " `ser models convert --trust-pickle --provenance FILE OLD.pkl NEW.ser` first."
        )
    verified = verify_artifact(data)
    if verified.reading_policy != ReadingPolicy() and not replace:
        raise ValueError(
            "The model already declares a reading policy. Pass --replace-policy to replace it."
        )
    declared = declare_reading_policy(verified, policy)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "model"
        with staged.open("xb") as stream:
            stream.write(declared)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(staged, destination)
        else:
            os.link(staged, destination)
    return {
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "output_sha256": hashlib.sha256(declared).hexdigest(),
    }


def _read_policy(path: Path) -> ReadingPolicy:
    try:
        return read_reading_policy(read_model_file(path))
    except AnalysisError:
        raise ValueError("The policy file could not be read.") from None
    except ValueError as err:
        raise ValueError(f"Invalid policy file. {err}") from None


def run_models_command(argv: Sequence[str]) -> int:
    """Runs the model inspection, policy declaration or conversion subcommand."""
    parser = argparse.ArgumentParser(prog="ser models", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="Verify and print a safe model manifest.")
    show.add_argument("file", type=Path)
    convert = commands.add_parser("convert", help=_TRUST_WARNING, description=_TRUST_WARNING)
    convert.add_argument("--trust-pickle", action="store_true", help=_TRUST_WARNING)
    convert.add_argument(
        "--provenance",
        type=Path,
        help="JSON file with licences, training audio and reading policy.",
    )
    convert.add_argument("pickle", type=Path)
    convert.add_argument("out", type=Path)
    declare = commands.add_parser(
        "set-policy",
        help="Declare a reading policy on a copy of a safe model.",
        description=_SET_POLICY,
    )
    declare.add_argument(
        "--policy", type=Path, required=True, help="JSON file with the reading policy."
    )
    declare.add_argument(
        "--replace-policy",
        action="store_true",
        help="Replace a policy the model already declares with exactly the file's.",
    )
    declare.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output file."
    )
    declare.add_argument("model", type=Path)
    declare.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "convert" and not args.trust_pickle:
        convert.error(f"{_TRUST_WARNING} Pass --trust-pickle to proceed.")
    if args.command == "set-policy":
        try:
            digests = _set_policy(
                args.model,
                args.out,
                args.policy,
                replace=args.replace_policy,
                overwrite=args.overwrite,
            )
        except (AnalysisError, OSError, ValueError) as err:
            print(f"ser models set-policy: {err}", file=sys.stderr)
            return 2
        print(json.dumps(digests, indent=2, sort_keys=True))
        return 0
    try:
        if args.command == "show":
            data = read_model_file(args.file)
            verified = verify_artifact(data)
            print(
                json.dumps(
                    {
                        "verified": True,
                        "model_sha256": hashlib.sha256(data).hexdigest(),
                        "manifest": verified.manifest,
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        else:
            print(_TRUST_WARNING, file=sys.stderr)
            _convert(args.pickle, args.out, args.provenance)
    except (AnalysisError, OSError, ValueError) as err:
        print(f"ser models {args.command}: {err}", file=sys.stderr)
        return 1
    return 0
