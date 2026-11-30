"""In-process checks of batch validation, checkpointing, and exit codes."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Never, cast

import pytest

from ser._internal.analysis import batch, worker
from ser._internal.analysis.batch import run_analyze_command
from ser._internal.models.artifact_cli import run_models_command
from ser.api import (
    UTTERANCE_SCHEMA_VERSION,
    AnalysisConfig,
    AnalysisModelLoadError,
    AnalysisModelNotConformingError,
    AnalysisModelUnavailableError,
    UtteranceAnalyzer,
    UtteranceRecord,
)
from ser.config import get_settings
from ser.runtime.contracts import MAX_WORKER_START_TIMEOUT_S, LanguageHint

_ROW = '{"id":"first","path":"audio/x.wav"}\n'
_NOTICE = "Loading a legacy pickle analysis model is deprecated; use a safe model artifact."
_LOAD_FAILED = "ser analyze: analysis could not complete; check the model and settings.\n"


_UNHURRIED_START = ("--worker-start-timeout", "600")


def _run(*args: str | Path) -> int:
    return run_analyze_command(list(map(str, args)), settings=get_settings())


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    path = tmp_path / "input.jsonl"
    path.write_text(_ROW)
    return path


@pytest.fixture
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(**kwargs: object) -> Never:
        raise AssertionError("The batch tried to load a model")

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)


@dataclass
class _StandInManifest:
    proven_languages: tuple[LanguageHint, ...] | None = None


@pytest.fixture
def model_manifest() -> _StandInManifest:
    return _StandInManifest()


@pytest.fixture
def analyzed_languages() -> list[LanguageHint | None]:
    return []


@pytest.fixture
def analyzed_paths(
    monkeypatch: pytest.MonkeyPatch,
    analyzed_languages: list[LanguageHint | None],
    model_manifest: _StandInManifest,
) -> list[Path]:
    paths: list[Path] = []

    class StandIn:
        def __init__(self, manifest: _StandInManifest) -> None:
            self.model_manifest = manifest

        def analyze(self, path: Path, *, language: LanguageHint | None = None) -> UtteranceRecord:
            paths.append(path)
            analyzed_languages.append(language)
            return {
                "schema_version": UTTERANCE_SCHEMA_VERSION,
                "ser_version": "1.0.0",
                "model_id": "test",
                "model_sha256": "a" * 64,
                "label_set_id": "test",
                "labels": None,
                "top_label": None,
                "confidence": None,
                "frames": None,
                "dimensions": None,
                "audio": {"duration_s": None, "input_sample_rate_hz": None},
                "status": "unreadable",
                "timing_ms": {"features": 0, "predict": 0},
                "confidence_floor": None,
                "proven_language_set_id": None,
            }

    @contextmanager
    def load(**kwargs: object) -> Iterator[StandIn]:
        yield StandIn(model_manifest)

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)
    return paths


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize("args", [("--threads", "0"), ("--dir", "private-directory"), ("--oops",)])
def test_batch_invalid_arguments_raise_exit_2(
    manifest: Path, args: tuple[str, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        _run("--manifest", manifest, "--out", manifest.parent / "out.jsonl", *args)
    assert error.value.code == 2
    assert capsys.readouterr().err.endswith("invalid arguments (see ser analyze --help)\n")


@pytest.fixture
def loaded_configs(monkeypatch: pytest.MonkeyPatch) -> list[AnalysisConfig]:
    configs: list[AnalysisConfig] = []

    def load(**kwargs: object) -> Never:
        configs.append(cast(AnalysisConfig, kwargs["config"]))
        raise AnalysisModelLoadError("private-model-path")

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)
    return configs


_TIMEOUT_REFUSED = (
    "\nser analyze: error: --worker-start-timeout takes seconds above 0 and at most 86400"
    " (see ser analyze --help)\n"
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("600.5", 600.5), (str(MAX_WORKER_START_TIMEOUT_S), MAX_WORKER_START_TIMEOUT_S)],
    ids=["option", "bound"],
)
def test_batch_worker_start_timeout_reaches_the_configuration(
    manifest: Path, loaded_configs: list[AnalysisConfig], value: str, expected: float
) -> None:
    out = manifest.parent / "out.jsonl"
    assert _run("--manifest", manifest, "--out", out, "--worker-start-timeout", value) == 1
    assert [config.worker_start_timeout_s for config in loaded_configs] == [expected]


def test_batch_worker_start_timeout_defaults_to_the_configurations(
    manifest: Path, loaded_configs: list[AnalysisConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass(frozen=True)
    class OtherDefault(AnalysisConfig):
        worker_start_timeout_s: float = 123.25

    monkeypatch.setattr(batch, "AnalysisConfig", OtherDefault)
    assert _run("--manifest", manifest, "--out", manifest.parent / "out.jsonl") == 1
    assert [config.worker_start_timeout_s for config in loaded_configs] == [123.25]
    assert "(default: 123.25; at most 86400)" in " ".join(batch._parser().format_help().split())


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize(
    "value",
    ["0", "-5", "nan", "inf", "1e308", repr(math.nextafter(MAX_WORKER_START_TIMEOUT_S, math.inf))],
)
def test_batch_refuses_a_worker_start_timeout_out_of_bounds(
    manifest: Path, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = manifest.parent / "out.jsonl"
    with pytest.raises(SystemExit) as error:
        _run("--manifest", manifest, "--out", out, f"--worker-start-timeout={value}")
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.startswith("usage: ser analyze")
    assert "[--worker-start-timeout SECONDS]" in stderr
    assert stderr.endswith(_TIMEOUT_REFUSED)


@pytest.mark.parametrize(
    ("value", "shown"), [("90", "90"), ("0.123456789", "0.123456789"), ("2.5", "2.5")]
)
def test_batch_names_the_option_when_the_worker_does_not_start_in_time(
    manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    value: str,
    shown: str,
) -> None:
    def load(**kwargs: object) -> Never:
        raise AnalysisModelLoadError(worker.START_TIMEOUT_MESSAGE)

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)
    out = manifest.parent / "out.jsonl"
    assert _run("--manifest", manifest, "--out", out, "--worker-start-timeout", value) == 1
    assert capsys.readouterr() == (
        "",
        f"ser analyze: the analysis worker did not start within {shown} s;"
        " raise --worker-start-timeout.\n",
    )


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize(
    ("flag", "source", "destination"),
    [
        ("--manifest", "missing.jsonl", "out.jsonl"),
        ("--manifest", "directory", "out.jsonl"),
        ("--dir", "missing-directory", "out.jsonl"),
        ("--dir", "input.jsonl", "out.jsonl"),
        ("--manifest", "input.jsonl", "missing-directory/out.jsonl"),
        ("--manifest", "input.jsonl", "input.jsonl/out.jsonl"),
        ("--manifest", "input.jsonl", "directory"),
    ],
)
def test_batch_bad_command_paths_exit_2(
    manifest: Path,
    flag: str,
    source: str,
    destination: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = manifest.parent
    directory = root / "directory"
    directory.mkdir()
    assert _run(flag, root / source, "--out", root / destination) == 2
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert stderr.startswith("ser analyze: ")
    assert str(root / source) not in stderr and str(root / destination) not in stderr
    assert set(root.iterdir()) == {manifest, directory}


@pytest.mark.usefixtures("no_model")
@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
def test_batch_unwritable_output_directory_fails_before_model_load(
    manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = manifest.parent / "read-only"
    directory.mkdir()
    out = directory / "out.jsonl"
    sidecar = directory / ".out.jsonl.lock"
    sidecar.touch()
    directory.chmod(0o555)
    try:
        if os.access(directory, os.W_OK):
            pytest.skip("process can write to read-only directories")
        assert _run("--manifest", manifest, "--out", out) == 1
        assert capsys.readouterr().err == "ser analyze: batch input or output I/O failed.\n"
        assert list(directory.iterdir()) == [sidecar]
    finally:
        directory.chmod(0o755)


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize(
    ("line", "message"),
    [(_ROW, "Duplicate ID in manifest row 2."), ("{\n", "Invalid manifest row 2.")],
)
def test_batch_invalid_manifest(
    manifest: Path, line: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest.write_text(_ROW + line)
    out = manifest.parent / "out.jsonl"
    assert _run("--manifest", manifest, "--out", out) == 2
    assert capsys.readouterr().err == f"ser analyze: {message}\n"
    assert not out.exists()


@pytest.mark.usefixtures("no_model")
def test_batch_empty_manifest_publishes_empty_output(
    manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest.write_bytes(b"")
    out = manifest.parent / "out.jsonl"
    assert _run("--manifest", manifest, "--out", out, "--summary") == 0
    assert out.read_bytes() == b""
    assert json.loads(capsys.readouterr().err) == {
        "read": 0,
        "analyzed": 0,
        "skipped": 0,
        "statuses": {},
    }


@pytest.mark.usefixtures("no_model")
@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o002, 0o400])
def test_batch_new_output_is_private(manifest: Path, umask: int) -> None:
    manifest.write_bytes(b"")
    out = manifest.parent / "out.jsonl"
    old_umask = os.umask(umask)
    try:
        assert _run("--manifest", manifest, "--out", out) == 0
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_batch_preserves_mode_on_partial_resume(
    manifest: Path, analyzed_paths: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out = manifest.parent / "out.jsonl"
    args = ("--manifest", manifest, "--out", out)
    assert _run(*args) == 0
    out.chmod(0o640)
    checkpoint = out.read_bytes()
    manifest.write_text(_ROW + '{"id":"second","path":"audio/y.wav"}\n')
    assert _run(*args, "--progress", "--summary") == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o640
    assert out.read_bytes().startswith(checkpoint)
    assert [json.loads(line)["id"] for line in out.read_bytes().splitlines()] == ["first", "second"]
    assert analyzed_paths == [manifest.parent / "audio/x.wav", manifest.parent / "audio/y.wav"]
    progress, summary = capsys.readouterr().err.splitlines()
    assert progress == "Analyzed 2/2"
    assert json.loads(summary) == {
        "read": 2,
        "analyzed": 1,
        "skipped": 1,
        "statuses": {"unreadable": 2},
    }


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize(
    "name",
    [
        ".private.jsonl.lock",
        ".private.jsonl.LOCK",
        "..private.jsonl.ser-batch-abcd_123",
        "..private.jsonl.SER-BATCH-ABCD_123",
    ],
)
def test_batch_refuses_reserved_output(
    manifest: Path, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest.write_bytes(b"")
    assert _run("--manifest", manifest, "--out", manifest.parent / name) == 2
    assert capsys.readouterr() == ("", "ser analyze: The output name is reserved.\n")
    assert set(manifest.parent.iterdir()) == {manifest}


@pytest.mark.usefixtures("no_model")
def test_batch_refuses_symlink_lock(manifest: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("fcntl")
    manifest.write_bytes(b"")
    out = manifest.parent / "out.jsonl"
    lock = manifest.parent / ".out.jsonl.lock"
    target = manifest.parent / "absent"
    lock.symlink_to(target)
    assert _run("--manifest", manifest, "--out", out) == 2
    assert capsys.readouterr() == ("", "ser analyze: The output lock is a symbolic link.\n")
    assert lock.readlink() == target
    assert set(manifest.parent.iterdir()) == {manifest, lock}


@pytest.mark.usefixtures("no_model")
def test_batch_held_lock_leaves_staging_untouched(
    manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fcntl = pytest.importorskip("fcntl")
    out = manifest.parent / "out.jsonl"
    stale = manifest.parent / ".out.jsonl.ser-batch-k3j9x_2q"
    stale.write_bytes(b"staging")
    with (manifest.parent / ".out.jsonl.lock").open("wb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _run("--manifest", manifest, "--out", out) == 2
    assert capsys.readouterr().err == "ser analyze: Another batch owns the output lock.\n"
    assert stale.read_bytes() == b"staging"
    assert not out.exists()


@pytest.mark.usefixtures("no_model")
def test_batch_removes_stale_staging_on_complete_resume(manifest: Path) -> None:
    pytest.importorskip("fcntl")
    manifest.write_bytes(b"")
    out = manifest.parent / "out.jsonl"
    out.touch()
    stale = manifest.parent / ".out.jsonl.ser-batch-k3j9x_2q"
    stale.touch()
    assert _run("--manifest", manifest, "--out", out) == 0
    assert not stale.exists()


@pytest.mark.usefixtures("no_model")
def test_batch_without_fcntl_keeps_stale_staging(
    manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "fcntl", None)
    manifest.write_bytes(b"")
    out = manifest.parent / "out.jsonl"
    stale = manifest.parent / ".out.jsonl.ser-batch-k3j9x_2q"
    stale.touch()
    assert _run("--manifest", manifest, "--out", out) == 0
    assert stale.exists()
    assert not (manifest.parent / ".out.jsonl.lock").exists()


@pytest.mark.usefixtures("analyzed_paths")
def test_batch_passes_each_resolved_language(
    manifest: Path, analyzed_languages: list[LanguageHint | None]
) -> None:
    manifest.write_text('{"id":"first","path":"audio/x.wav","language":"en"}\n')
    with manifest.open("a") as stream:
        stream.write('{"id":"second","path":"audio/y.wav","language":null}\n')
    assert (
        _run("--manifest", manifest, "--out", manifest.parent / "hinted.jsonl", "--language", "es")
        == 0
    )
    manifest.write_text(_ROW)
    assert _run("--manifest", manifest, "--out", manifest.parent / "unhinted.jsonl") == 0
    assert analyzed_languages == ["en", "es", None]


def test_batch_refuses_an_unproven_resume_hint_before_analysis(
    manifest: Path,
    analyzed_paths: list[Path],
    model_manifest: _StandInManifest,
    capsys: pytest.CaptureFixture[str],
) -> None:
    model_manifest.proven_languages = ("en",)
    out = manifest.parent / "out.jsonl"
    args = ("--manifest", manifest, "--out", out)
    assert _run(*args, "--language", "en") == 0
    row = json.loads(out.read_bytes())
    labels = {"calm": 1.0}
    row["record"].update(
        status="ok",
        proven_language_set_id="test/en",
        labels=labels,
        top_label="calm",
        confidence=1.0,
        frames=[{"start_s": 0.0, "end_s": 1.0, "labels": labels}],
        audio={"duration_s": 1.0, "input_sample_rate_hz": 16000},
    )
    checkpoint = (json.dumps(row) + "\n").encode()
    out.write_bytes(checkpoint)
    with manifest.open("a") as stream:
        stream.write('{"id":"second","path":"audio/y.wav"}\n')
    analyzed_paths.clear()

    assert _run(*args, "--language", "es") == 2
    assert capsys.readouterr() == (
        "",
        "ser analyze: The existing output was written with another language hint.\n",
    )
    assert analyzed_paths == []
    assert out.read_bytes() == checkpoint


@pytest.mark.usefixtures("no_model")
@pytest.mark.parametrize(
    ("checkpoint", "diagnostic"),
    [
        (b'{"id":"first"}', "ordered input prefix"),
        (b'{"id":"first","record":{}}\n', "utterance record"),
    ],
)
def test_batch_rejects_invalid_checkpoint(
    manifest: Path, checkpoint: bytes, diagnostic: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out = manifest.parent / "out.jsonl"
    out.write_bytes(checkpoint)
    assert _run("--manifest", manifest, "--out", out) == 2
    assert diagnostic in capsys.readouterr().err
    assert out.read_bytes() == checkpoint


@pytest.mark.parametrize(
    ("error", "diagnostic"),
    [
        (AnalysisModelNotConformingError, "--allow-legacy-baseline"),
        (AnalysisModelUnavailableError, "check the model and settings"),
    ],
)
def test_batch_model_load_error_exits_1(
    manifest: Path,
    error: type[Exception],
    diagnostic: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def load(**kwargs: object) -> Never:
        raise error("private-model-path")

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)
    out = manifest.parent / "out.jsonl"
    assert _run("--manifest", manifest, "--out", out) == 1
    stderr = capsys.readouterr().err
    assert diagnostic in stderr and "private-model-path" not in stderr
    assert not out.exists()


def _dependency_warning(message: str, category: type[Warning]) -> None:
    warnings.warn(message, category, stacklevel=1)


def _warn_during_load(
    monkeypatch: pytest.MonkeyPatch, before: Callable[[], None], *, fail: bool = False
) -> None:
    loaded = cast(Callable[..., object], batch.load_reporting_legacy_notice)

    def load(**kwargs: object) -> object:
        before()
        if fail:
            raise AnalysisModelLoadError("private-model-path")
        return loaded(**kwargs)

    monkeypatch.setattr(batch, "load_reporting_legacy_notice", load)


def _assert_api_load_warns(model: Path) -> None:
    with pytest.warns(FutureWarning) as raised:
        UtteranceAnalyzer.inspect_model(
            profile="fast", model_path=model, allow_legacy_baseline=True
        )
    assert [(item.filename, str(item.message)) for item in raised] == [(__file__, _NOTICE)]


@pytest.mark.usefixtures("analyzed_paths")
def test_batch_keeps_a_filtered_load_warning_hidden(
    manifest: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _warn_during_load(
        monkeypatch,
        lambda: _dependency_warning("cache migration for /private/caller-model.ser", FutureWarning),
    )
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", "cache migration", FutureWarning)
        assert _run("--manifest", manifest, "--out", manifest.parent / "out.jsonl") == 0
    assert capsys.readouterr() == ("", "")
    assert shown == []


@pytest.mark.usefixtures("analyzed_paths")
@pytest.mark.parametrize("module_filter", [False, True], ids=["default", "module-ignored"])
def test_batch_leaves_other_load_warnings_to_python(
    manifest: Path,
    module_filter: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def twice() -> None:
        for _ in range(2):
            _dependency_warning("duplicate during load", UserWarning)

    _warn_during_load(monkeypatch, twice)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("default")
        if module_filter:
            warnings.filterwarnings("ignore", category=UserWarning, module=re.escape(__name__))
        assert _run("--manifest", manifest, "--out", manifest.parent / "out.jsonl") == 0
    assert capsys.readouterr() == ("", "")
    assert [str(item.message) for item in shown] == (
        [] if module_filter else ["duplicate during load"]
    )


def test_batch_failed_load_keeps_its_warnings(
    manifest: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _warn_during_load(
        monkeypatch, lambda: _dependency_warning("raised before failing", UserWarning), fail=True
    )
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("default")
        assert _run("--manifest", manifest, "--out", manifest.parent / "out.jsonl") == 1
    assert capsys.readouterr() == ("", _LOAD_FAILED)
    assert [str(item.message) for item in shown] == ["raised before failing"]


@pytest.mark.parametrize("action", ["always", "ignore"])
def test_batch_prints_the_legacy_notice_once_per_load(
    manifest: Path,
    fast_model_path: Path,
    action: Literal["always", "ignore"],
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ("--manifest", manifest, "--model", fast_model_path, "--allow-legacy-baseline")
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter(action, FutureWarning)
        # A real worker starts here; a busy machine must not fail it for the start limit.
        assert _run(*args, "--out", manifest.parent / "out.jsonl", *_UNHURRIED_START) == 0
    assert capsys.readouterr() == ("", f"ser analyze: {_NOTICE}\n")
    assert shown == []
    _assert_api_load_warns(fast_model_path)


def test_batch_failed_legacy_load_uninstalls_the_notice(
    manifest: Path,
    fast_model_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"\x80\x05private-model-content")
    args = ("--manifest", manifest, "--out", manifest.parent / "out.jsonl", "--model", corrupt)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        assert _run(*args, "--allow-legacy-baseline") == 1
    assert capsys.readouterr() == ("", f"ser analyze: {_NOTICE}\n{_LOAD_FAILED}")
    assert shown == []
    _assert_api_load_warns(fast_model_path)


def _convert_to_safe(legacy: Path, directory: Path) -> Path:
    provenance = directory / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "training_audio": {
                    "sample_rate_hz": 16_000,
                    "channels": 1,
                    "canonical_conversion": True,
                },
                "datasets": [
                    {
                        "name": "synthetic",
                        "licence": "MIT",
                        "licence_class": "open",
                        "source": "generated",
                    }
                ],
            }
        )
    )
    safe = directory / "model.ser"
    argv = ["convert", "--trust-pickle", "--provenance", str(provenance), str(legacy), str(safe)]
    assert run_models_command(argv) == 0
    return safe


@pytest.mark.parametrize("opt_in", [(), ("--allow-legacy-baseline",)], ids=["plain", "opt-in"])
def test_batch_safe_model_prints_no_legacy_notice(
    manifest: Path,
    fast_model_path: Path,
    tmp_path: Path,
    opt_in: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    model = _convert_to_safe(fast_model_path, tmp_path)
    capsys.readouterr()
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        out = manifest.parent / "out.jsonl"
        assert _run("--manifest", manifest, "--out", out, "--model", model, *opt_in) == 0
    assert capsys.readouterr() == ("", "")
    assert shown == []
