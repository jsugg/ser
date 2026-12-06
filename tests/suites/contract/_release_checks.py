"""The release checks that run outside the suite's own analysers, through command lines.

U1 runs ``scripts/workflows/check_core_install.sh`` for Python 3.12, plain and with
``--reference``; for a medium record, U1 medium also runs
``scripts/workflows/check_medium_onnx_install.sh`` for Python 3.12. U7 p95 and U8 run
``perf.run --release-check u7`` and ``u8`` on the model the release record names, and
accept the verdict only if it validates against ``perf/release.schema.json``, passed on a
clean host, measured the record's digest and came from this checkout's HEAD with a clean
tree.

The release record is a JSON file outside the repository, conforming to
``release_record.schema.json``; the release target passes its path in
``SER_RELEASE_RECORD`` and the directory for the verdicts and logs in
``SER_RELEASE_ARTEFACTS``. Outside the release target every check skips. Inside it a
missing, unreadable or invalid record, or a model file with another digest, fails U1
medium, U7 p95 and U8 with one line each; U1 does not read the record.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn

import pytest
from tests.suites.contract._onnx_graph import OnnxGraph
from tests.suites.contract._release_gate import in_release_gate
from tests.suites.unit.analysis._json_schema_subset import validate

RECORD_ENV = "SER_RELEASE_RECORD"
RECORD_DIR_ENV = "SER_RELEASE_RECORD_DIR"
ARTEFACTS_ENV = "SER_RELEASE_ARTEFACTS"
RECORD_SCHEMA = Path(__file__).with_name("release_record.schema.json")
ROOT = Path(__file__).resolve().parents[3]
CORE_INSTALL_PYTHON = "3.12"
CORE_INSTALL_TIMEOUT_S = 1800
HARNESS_TIMEOUT_S = 3600
ONNX_PATH_ENV = "SER_MEDIUM_ONNX_PATH"


@dataclass(frozen=True)
class ReleaseRecord:
    model_path: Path
    model_sha256: str
    profile: Literal["fast", "medium"]
    onnx_graph: OnnxGraph | None = None


def _fail(message: str) -> NoReturn:
    raise pytest.fail.Exception(message, pytrace=False)


def _skip_outside_the_release_target(config: pytest.Config, needs: str) -> None:
    if not in_release_gate(config):
        pytest.skip(f"a release check; runs only in make test-release-gate ({needs})")


def _check_release_graph(model: bytes, graph: OnnxGraph) -> None:
    from ser._internal.models.artifact_safe import verify_artifact
    from ser._internal.repr.onnx_xlsr import PINNED_ONNX_GRAPHS

    try:
        head = verify_artifact(model)
    except ValueError as error:
        _fail(f"the release record's medium head cannot be verified: {error}")
    spec, runtime = head.encoder_spec, head.encoder_runtime
    if spec is None or runtime is None or head.profile != "medium":
        _fail("the release record's model must be a medium ONNX head")
    if (graph.sha256, graph.size_bytes) != (runtime.onnx_sha256, runtime.onnx_size_bytes):
        _fail("the record's graph does not match the head's pin")
    repo, _, revision = spec.model_id.partition("@")
    pin = PINNED_ONNX_GRAPHS.get((repo, revision))
    if pin is None or (graph.sha256, graph.size_bytes) != (pin.sha256, pin.size_bytes):
        _fail("the record's graph does not match the project's pin for the head's encoder")


def release_record() -> ReleaseRecord:
    """The named release record, with its artifact digests checked."""
    given = os.environ.get(RECORD_ENV, "")
    if not given:
        _fail("no release record: run make test-release-gate RELEASE_RECORD=<record.json>")
    path = Path(os.environ.get(RECORD_DIR_ENV, "")) / given
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        _fail(f"the release record {given} cannot be read: {error}")
    errors = validate(record, json.loads(RECORD_SCHEMA.read_text(encoding="utf-8")))
    if errors:
        _fail(f"the release record {given} fails {RECORD_SCHEMA.name}: {'; '.join(errors)}")
    details = record.get("onnx_graph")
    profile = record.get("profile", "medium" if details is not None else "fast")
    if profile == "medium" and details is None:
        _fail("the medium profile requires onnx_graph")
    if profile == "fast" and details is not None:
        _fail("the fast profile cannot name onnx_graph")
    model = Path(record["model_path"])
    try:
        model_bytes = model.read_bytes()
        digest = hashlib.sha256(model_bytes).hexdigest()
    except OSError as error:
        _fail(f"the release record's model file cannot be read: {error}")
    if digest != record["model_sha256"]:
        _fail(f"the model file's SHA-256 is {digest}, the record says {record['model_sha256']}")
    graph = None
    if details is not None:
        graph = OnnxGraph(Path(details["path"]), details["sha256"], details["size_bytes"])
        try:
            with graph.path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if size != graph.size_bytes:
                    _fail(f"the graph file's size is {size}, the record says {graph.size_bytes}")
                graph_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as error:
            _fail(f"the release record's graph file cannot be read: {error}")
        if graph_digest != graph.sha256:
            _fail(f"the graph file's SHA-256 is {graph_digest}, the record says {graph.sha256}")
        _check_release_graph(model_bytes, graph)
    return ReleaseRecord(model, digest, profile, graph)


def _artefacts() -> Path:
    given = os.environ.get(ARTEFACTS_ENV, "")
    if not given:
        _fail(f"the release target names no artefact directory in {ARTEFACTS_ENV}")
    directory = Path(given)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _environment() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if not key.startswith("SER_CONTRACT_")}


def _last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no output"


def check_core_install(config: pytest.Config) -> None:
    """U1: the built wheel, installed with its core dependencies, analyses and scores as
    the locked environment does."""
    _skip_outside_the_release_target(config, "the clean-install check of the built wheel")
    artefacts = _artefacts()
    script = ROOT / "scripts" / "workflows" / "check_core_install.sh"
    for mode, options in (("check", ()), ("reference", ("--reference",))):
        started = time.monotonic()
        result = subprocess.run(
            [str(script), *options, CORE_INSTALL_PYTHON],
            cwd=ROOT,
            env=_environment(),
            capture_output=True,
            text=True,
            timeout=CORE_INSTALL_TIMEOUT_S,
        )
        (artefacts / f"u1-core-install-{mode}.log").write_text(
            result.stdout + result.stderr, encoding="utf-8"
        )
        print(
            f"U1 check_core_install.sh {' '.join(options)} exited {result.returncode} "
            f"in {time.monotonic() - started:.0f} s"
        )
        if result.returncode != 0:
            _fail(
                f"check_core_install.sh {' '.join((*options, CORE_INSTALL_PYTHON))} exited "
                f"{result.returncode}: {_last_line(result.stderr or result.stdout)}"
            )


def check_medium_onnx_install(config: pytest.Config) -> None:
    """U1 medium: for a medium release record, the built wheel, installed with only the
    ``medium-onnx`` extra, loads a medium ONNX model and analyses inline and in a worker
    without importing PyTorch or Transformers."""
    _skip_outside_the_release_target(config, "the clean medium-onnx install of the built wheel")
    record = release_record()
    if record.profile != "medium":
        print(
            f"U1 medium: check_medium_onnx_install.sh not needed, the record names {record.profile}"
        )
        return
    artefacts = _artefacts()
    script = ROOT / "scripts" / "workflows" / "check_medium_onnx_install.sh"
    started = time.monotonic()
    result = subprocess.run(
        [str(script), CORE_INSTALL_PYTHON],
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=CORE_INSTALL_TIMEOUT_S,
    )
    (artefacts / "u1-medium-onnx-install.log").write_text(
        result.stdout + result.stderr, encoding="utf-8"
    )
    print(
        f"U1 check_medium_onnx_install.sh exited {result.returncode} "
        f"in {time.monotonic() - started:.0f} s"
    )
    if result.returncode != 0:
        _fail(
            f"check_medium_onnx_install.sh {CORE_INSTALL_PYTHON} exited {result.returncode}: "
            f"{_last_line(result.stderr or result.stdout)}"
        )


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        check=True,
        env={key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    ).stdout.strip()


def check_release_verdict(config: pytest.Config, check: str) -> dict[str, Any]:
    """U7 p95 or U8: the harness's own release check on the record's model."""
    _skip_outside_the_release_target(
        config, f"perf.run --release-check {check} on the release model"
    )
    record = release_record()
    artefacts = _artefacts()
    started = time.monotonic()
    env = _environment()
    env.pop(ONNX_PATH_ENV, None)
    if record.onnx_graph is not None:
        env[ONNX_PATH_ENV] = str(record.onnx_graph.path)
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "perf.run",
            "--release-check",
            check,
            "--profile",
            record.profile,
            "--model-path",
            str(record.model_path),
            "--model-sha256",
            record.model_sha256,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=HARNESS_TIMEOUT_S,
    )
    (artefacts / f"{check}.json").write_text(result.stdout, encoding="utf-8")
    (artefacts / f"{check}.log").write_text(result.stderr, encoding="utf-8")
    print(
        f"{check.upper()} perf.run --release-check exited {result.returncode} "
        f"in {time.monotonic() - started:.0f} s"
    )
    try:
        verdict = json.loads(result.stdout)
    except ValueError:
        verdict = None
    summary = (
        ", ".join(
            f"{key} {verdict[key]}"
            for key in ("passed", "error", "measured", "limit", "first_result_s")
            if key in verdict
        )
        if isinstance(verdict, dict)
        else _last_line(result.stderr)
    )
    if result.returncode != 0:
        _fail(f"perf.run --release-check {check} exited {result.returncode}: {summary}")
    if not isinstance(verdict, dict):
        _fail(f"perf.run --release-check {check} printed no JSON verdict")
    schema = json.loads((ROOT / "perf" / "release.schema.json").read_text(encoding="utf-8"))
    errors = validate(verdict, schema)
    if errors:
        _fail(f"the {check} verdict fails perf/release.schema.json: {'; '.join(errors)}")
    if verdict["check"] != check:
        _fail(f"the verdict is for check {verdict['check']}, not {check}")
    if verdict["passed"] is not True:
        _fail(f"the {check} verdict did not pass: {summary}")
    if verdict["clean_host"] is not True:
        _fail(f"the {check} verdict's host was not clean: {'; '.join(verdict['noisy_reasons'])}")
    measured = verdict["model"]["model_sha256"]
    if measured != record.model_sha256:
        _fail(f"the {check} verdict measured model {measured}, the record names another")
    profile = verdict["model"]["profile"]
    if profile != record.profile:
        _fail(f"the {check} verdict measured profile {profile}, the record names {record.profile}")
    head = _git("rev-parse", "HEAD")
    if verdict["ser"]["commit"] != head:
        _fail(f"the {check} verdict is for commit {verdict['ser']['commit']}, not HEAD {head}")
    uncommitted = _git("status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none")
    if verdict["ser"]["dirty"] is not False or uncommitted:
        _fail(f"the {check} verdict comes from a checkout with uncommitted changes")
    return verdict
