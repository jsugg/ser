"""Model inspection, reading policy declaration and explicit trusted migration from legacy pickle."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import signal
import stat
import sys
import threading
from collections.abc import Sequence
from dataclasses import fields
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

from ser._internal.analysis.artifact import read_model_file
from ser._internal.analysis.errors import AnalysisError
from ser._internal.models.artifact_safe import (
    MAGIC,
    MAX_FILE_SIZE,
    ConversionProvenance,
    InvalidModelDataError,
    ReadingPolicy,
    VerifiedArtifact,
    declare_reading_policy,
    encode_model,
    manifest_is_canonical,
    read_conversion_provenance,
    read_reading_policy,
    verify_artifact,
)
from ser._internal.utils.feature_version import feature_version_from_revision

_TRUST_WARNING = "Conversion unpickles and can execute code. Only convert files you trust."
_SET_POLICY = (
    "Write a copy of a verified safe model that declares the reading policy in a JSON file:"
    " confidence_floor, proven_language_set or both. The weights payload is copied byte for"
    " byte. Every other manifest field is kept: byte for byte when the input manifest is in the"
    " canonical encoding that training and conversion write, and otherwise equal in value, with"
    " a line on stderr saying the manifest was re-encoded. The SHA-256 of the input and of the"
    " copy are printed; a changed policy changes the digest. A model that already declares a"
    " policy is refused unless --replace-policy is given; the copy then declares exactly the"
    " file's policy, so a key absent from the file is absent from the copy. The copy is first"
    " written to .OUT.set-policy-partial beside OUT; a kill can leave that file, which is safe"
    " to delete, and the next run for the same OUT deletes it. Nothing is unpickled: convert a"
    " legacy pickle with `ser models convert` first."
)


def _enabled_features(dimension: int | None) -> tuple[str, ...] | None:
    from ser._internal.repr.handcrafted import HandcraftedBackend
    from ser.config import FeatureFlags

    names = tuple(field.name for field in fields(FeatureFlags) if field.name != "mfcc_stats")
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


class _Refused(Exception):
    pass


def _resolve(path: Path, refusal: str) -> Path:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        raise _Refused(refusal) from None
    try:
        os.stat(path)
    except OSError as err:
        # Python 3.13 resolves a symbolic-link loop without raising.
        if err.errno == errno.ELOOP:
            raise _Refused(refusal) from None
    return resolved


def _read(path: Path) -> bytes:
    try:
        return read_model_file(path)
    except AnalysisError as err:
        raise _Refused(str(err)) from None


def _verify(data: bytes) -> VerifiedArtifact:
    try:
        return verify_artifact(data)
    except ValueError as err:
        raise _Refused(str(err)) from None


def _convert(source: Path, destination: Path, provenance: Path | None) -> None:
    if _resolve(source, "The model file could not be read.") == _resolve(
        destination, "The destination could not be resolved."
    ):
        raise _Refused("The source and destination must be different files.")
    try:
        taken = destination_taken(destination)
    except OSError as err:
        raise _Refused(str(err)) from None
    if taken:
        raise _Refused("The destination already exists.")
    metadata = _read_provenance(provenance) if provenance is not None else ConversionProvenance()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = TemporaryDirectory(dir=destination.parent)
    except OSError as err:
        raise _Refused(str(err)) from None
    with staging as directory:
        encoded, version_mismatch = _encode_legacy(_read(source), metadata)
        staged = Path(directory) / "model"
        try:
            with staged.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staged, destination)
        except OSError as err:
            raise _Refused(str(err)) from None

    if version_mismatch:
        print(
            "Legacy model was saved with a different scikit-learn version; "
            "check prediction parity with the original environment.",
            file=sys.stderr,
        )


def _read_provenance(path: Path) -> ConversionProvenance:
    try:
        data = read_model_file(path)
    except AnalysisError:
        raise _Refused("The provenance file could not be read.") from None
    try:
        return read_conversion_provenance(data)
    except ValueError as err:
        raise _Refused(f"Invalid provenance file. {err}") from None


def _encode_legacy(data: bytes, provenance: ConversionProvenance) -> tuple[bytes, bool]:
    from ser._internal.analysis.legacy import load_legacy

    try:
        loaded, version_mismatch = load_legacy(data)
    except MemoryError:
        raise
    except Exception as err:
        raise _Refused("Could not read the trusted legacy model envelope.") from err
    metadata = loaded.artifact_metadata
    if metadata is None or (metadata["profile"], metadata["backend_id"]) not in (
        ("fast", "handcrafted"),
        ("medium", "hf_xlsr"),
        ("accurate", "hf_whisper"),
    ):
        raise _Refused(
            "Only fast handcrafted, medium XLS-R and accurate Whisper envelopes can be converted."
        )
    with_encoder = metadata["profile"] != "fast"
    encoder = metadata.get("backend_model_id") if with_encoder else None
    if with_encoder and not isinstance(encoder, str):
        raise _Refused("The encoder requires a pinned model id.")
    revision = metadata.get("model_revision")
    model_id = revision if isinstance(revision, str) else (encoder or "fast-handcrafted")
    split = metadata.get("split_ledger_digest")
    created = metadata.get("created_at_utc")
    if loaded.expected_feature_size != getattr(loaded.model, "n_features_in_", None):
        raise _Refused("Legacy model feature dimensions disagree.")
    try:
        feature_version = 1 if with_encoder else feature_version_from_revision(revision)
    except ValueError as err:
        raise _Refused(str(err)) from None
    try:
        encoded = encode_model(
            loaded.model,
            model_id=cast(str, model_id),
            profile=cast(Literal["fast", "medium", "accurate"], metadata["profile"]),
            encoder_model_id=cast(str | None, encoder),
            encoder_licence=provenance.encoder,
            enabled_features=(
                None if with_encoder else _enabled_features(loaded.expected_feature_size)
            ),
            feature_version=feature_version,
            frame_size_seconds=cast(float, metadata["frame_size_seconds"]),
            frame_stride_seconds=cast(float, metadata["frame_stride_seconds"]),
            pooling_strategy=cast(str, metadata["pooling_strategy"]),
            training_audio=provenance.training_audio,
            datasets=provenance.datasets,
            reading_policy=provenance.reading_policy,
            split_ledger_digest=split if isinstance(split, str) else None,
            created_at=created if isinstance(created, str) else None,
        )
    except InvalidModelDataError as err:
        raise _Refused(str(err)) from None

    return encoded, version_mismatch


_STAGING = ".{}.set-policy-partial"
_NOT_CANONICAL = (
    "The input manifest is not in canonical encoding;"
    " the copy's manifest was re-encoded, with every retained field equal in value."
)


class _Terminated(BaseException):
    pass


def _terminate(signum: int, frame: object) -> None:
    raise _Terminated


def _read_input(path: Path) -> tuple[bytes, os.stat_result]:
    """The one read of the input, with the identity of the file it came from."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        raise ValueError("No model file is available.") from None
    except OSError:
        raise ValueError("The model file could not be read.") from None
    with os.fdopen(descriptor, "rb") as stream:
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("The model must be a regular file.")
            if info.st_size > MAX_FILE_SIZE:
                raise ValueError("Invalid model file size.")
            data = stream.read(MAX_FILE_SIZE + 1)
        except OSError:
            raise ValueError("The model file could not be read.") from None
    if len(data) > MAX_FILE_SIZE:
        raise ValueError("Invalid model file size.")
    return data, info


def _is(info: os.stat_result, other: os.stat_result | None) -> bool:
    return other is not None and (other.st_dev, other.st_ino) == (info.st_dev, info.st_ino)


def _check_output(directory: int, name: str, source: os.stat_result, *, overwrite: bool) -> None:
    """Refuses an entry ``name`` in ``directory`` that is the input, or exists without overwrite."""
    try:
        try:
            entry = os.stat(name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            return
        target: os.stat_result | None = entry
        if stat.S_ISLNK(entry.st_mode):
            try:
                target = os.stat(name, dir_fd=directory)
            except FileNotFoundError:
                target = None
    except OSError as err:
        raise ValueError(f"The output could not be inspected: {err.strerror}.") from None
    if _is(source, entry) or _is(source, target):
        raise ValueError("The input and output must be different files.")
    if not overwrite:
        raise ValueError("The output already exists. Pass --overwrite to replace it.")


def _refuse_input_as_staging(directory: int, staging: str, source: os.stat_result) -> None:
    """Refuses to run when the staging name is the input: stale-file removal would delete it."""
    try:
        entry = os.stat(staging, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as err:
        raise ValueError(f"The output could not be inspected: {err.strerror}.") from None
    if _is(source, entry):
        raise ValueError(
            f"The input is this command's staging file for that output ({staging}); copy it to"
            " another name first."
        )


def _remove_staging(directory: int, staging: str) -> None:
    try:
        os.unlink(staging, dir_fd=directory)
    except FileNotFoundError:
        pass


def _publish(
    directory: int, name: str, data: bytes, source: os.stat_result, *, overwrite: bool
) -> None:
    """Stages ``data`` beside ``name`` and links or renames it into place in ``directory``."""
    staging = _STAGING.format(name)
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _terminate) if main else None
    previous = signal.SIG_DFL if previous is None else previous
    published = False
    try:
        _remove_staging(directory, staging)
        descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=directory)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(descriptor, view) :]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _check_output(directory, name, source, overwrite=overwrite)
        if overwrite:
            os.rename(staging, name, src_dir_fd=directory, dst_dir_fd=directory)
            published = True
        else:
            try:
                os.link(staging, name, src_dir_fd=directory, dst_dir_fd=directory)
            except FileExistsError:
                raise ValueError(
                    "The output already exists. Pass --overwrite to replace it."
                ) from None
    except OSError as err:
        raise ValueError(f"The output could not be written: {err.strerror}.") from None
    finally:
        if not published:
            try:
                _remove_staging(directory, staging)
            except OSError:
                pass
        if main:
            signal.signal(signal.SIGTERM, previous)


def _set_policy(
    source: Path, destination: Path, policy_path: Path, *, replace: bool, overwrite: bool
) -> tuple[dict[str, str], bool]:
    name = destination.name
    if name in ("", ".", ".."):
        raise ValueError("The output must name a file.")
    policy = _read_policy(policy_path)
    data, identity = _read_input(source)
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
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as err:
        raise ValueError(f"The output directory could not be opened: {err.strerror}.") from None
    try:
        _check_output(directory, name, identity, overwrite=overwrite)
        _refuse_input_as_staging(directory, _STAGING.format(name), identity)
        _publish(directory, name, declared, identity, overwrite=overwrite)
    finally:
        os.close(directory)
    digests = {
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "output_sha256": hashlib.sha256(declared).hexdigest(),
    }
    return digests, manifest_is_canonical(data, verified)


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
            digests, canonical = _set_policy(
                args.model,
                args.out,
                args.policy,
                replace=args.replace_policy,
                overwrite=args.overwrite,
            )
        except (AnalysisError, OSError, ValueError) as err:
            print(f"ser models set-policy: {err}", file=sys.stderr)
            return 2
        except _Terminated:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
            raise
        if not canonical:
            print(f"ser models set-policy: {_NOT_CANONICAL}", file=sys.stderr)
        print(json.dumps(digests, indent=2, sort_keys=True))
        return 0
    try:
        if args.command == "convert":
            _convert(args.pickle, args.out, args.provenance)
            print(_TRUST_WARNING, file=sys.stderr)
            return 0
        data = _read(args.file)
        verified = _verify(data)
    except _Refused as err:
        print(f"ser models {args.command}: {err}", file=sys.stderr)
        return 2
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
    return 0
