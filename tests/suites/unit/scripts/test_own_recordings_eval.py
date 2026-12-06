"""Tests for scripts/own_recordings_eval.py and its companion CSV template."""

from __future__ import annotations

import ast
import csv
import importlib.util
import json
import math
import os
import random
import stat
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.suites.unit.analysis._json_schema_subset import unsupported_keywords, validate
from tests.suites.unit.analysis._stand_ins import (
    CANONICAL_RATE_HZ,
    LABELS,
    noise,
    silence,
    tone,
    write_model,
    write_wav,
)

from ser._internal.bench import scoring
from ser._internal.bench.contracts import PredictionRow
from ser._internal.features.feature_extractor import extract_feature_from_signal
from ser.api import AnalysisConfig
from ser.runtime.contracts import (
    MAX_WORKER_START_TIMEOUT_S,
    ModelCalibration,
    ModelIdentity,
    ModelManifest,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_PATH = REPO_ROOT / "scripts" / "own_recordings_eval.py"
TEMPLATE_PATH = REPO_ROOT / "scripts" / "own_recordings_template.csv"
STATUS_SCHEMA_PATH = (
    REPO_ROOT / "ser" / "_internal" / "bench" / "schemas" / "own-recordings.schema.json"
)


@pytest.fixture(scope="module")
def stand_in_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Writes one tiny stand-in fast model in a marker-named directory."""
    model_dir = tmp_path_factory.mktemp("LEAK_MARKER_MODEL_DIR_7f3a")
    feature_size = int(extract_feature_from_signal(tone(1.5), CANONICAL_RATE_HZ).shape[0])
    return write_model(
        model_dir / "LEAK_MARKER_MODEL_FILE_8b2c.pkl",
        feature_size=feature_size,
        labels=LABELS,
        seed=7,
    )


def _run_eval(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def eval_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("own_recordings_eval", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def controlled_eval(eval_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    class Analyzer:
        model_manifest = SimpleNamespace(identity=SimpleNamespace(model_id="stand-in"))

        def __enter__(self) -> Analyzer:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def analyze(self, path: Path, *, language: str) -> dict[str, str | None]:
            if path.stem == "silent":
                return {"status": "silent", "top_label": None}
            if path.stem == "missing":
                return {"status": "unreadable", "top_label": None}
            return {"status": "ok", "top_label": path.stem}

    monkeypatch.setattr(eval_module.UtteranceAnalyzer, "load", lambda **kwargs: Analyzer())
    return eval_module


def _write_labels(tmp_path: Path, rows: str) -> Path:
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("recording,language,label,energy,pleasantness\n" + rows, encoding="utf-8")
    return csv_path


def _read_status(path: Path) -> list[dict[str, object]]:
    schema = json.loads(STATUS_SCHEMA_PATH.read_bytes())
    assert not unsupported_keywords(schema)
    status = json.loads(path.read_bytes())
    assert not validate(status, schema)
    languages: list[dict[str, object]] = status["languages"]
    assert all(entry["turns"] is None or type(entry["turns"]) is int for entry in languages)
    return languages


def test_script_imports_only_public_ser_api() -> None:
    """The evaluation script must only touch SER through ser.api."""
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    ser_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "ser" or alias.name.startswith("ser."):
                    ser_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == "ser" or node.module.startswith("ser."):
                ser_imports.append(node.module)

    assert ser_imports, "Expected at least one ser.api import."
    assert all(name == "ser.api" for name in ser_imports), f"Non-public SER imports: {ser_imports}"


def test_template_and_help_document_usage_and_coarse_mapping(eval_module: ModuleType) -> None:
    """Template CSV is valid and --help documents how to fill it and coarse axes."""
    assert TEMPLATE_PATH.is_file()
    with TEMPLATE_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows, "Template CSV should include example rows."
    assert set(rows[0].keys()) == {"recording", "language", "label", "energy", "pleasantness"}
    allowed_labels = set(LABELS) | {"unsure"}
    for row in rows:
        assert row["label"] in allowed_labels
        assert row["energy"] in {"", "high", "low"}
        assert row["pleasantness"] in {"", "pleasant", "unpleasant"}

    result = _run_eval("--help")
    assert result.returncode == 0, result.stderr
    help_text = result.stdout
    assert (
        "--worker-start-timeout SECONDS Time the analysis worker may take to start; a first"
        " start compiles the feature code and can take longer on a busy machine"
        f" (default: 60.0; at most {MAX_WORKER_START_TIMEOUT_S:g})"
    ) in " ".join(help_text.split())
    heading = "How to fill scripts/own_recordings_template.csv:\n"
    assert heading in help_text
    instructions = help_text.split(heading, 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(instructions) == 10
    assert all(line.lstrip().startswith(f"{i}. ") for i, line in enumerate(instructions, start=1))
    mapping_text = help_text.split("Coarse axis mapping from SER's 8 labels:\n", 1)[1]
    mapping_lines = {
        pole.strip(): labels.strip().split(", ")
        for line in mapping_text.split("\n\n", 1)[0].splitlines()
        for pole, _, labels in [line.partition(":")]
        if labels
    }
    assert mapping_lines == {
        pole: sorted(label for label, mapped in axis.items() if mapped == value)
        for axis, pole, value in (
            (eval_module.ENERGY_AXIS_MAP, "high", "high"),
            (eval_module.ENERGY_AXIS_MAP, "low", "low"),
            (eval_module.PLEASANTNESS_AXIS_MAP, "pleasant", "pleasant"),
            (eval_module.PLEASANTNESS_AXIS_MAP, "unpleasant", "unpleasant"),
            (
                eval_module.PLEASANTNESS_AXIS_MAP,
                "unmapped (excluded from pleasantness agreement)",
                None,
            ),
        )
    }


@pytest.mark.parametrize(
    ("profile_args", "expected"),
    [((), "fast"), (("--profile", "medium"), "medium"), (("--profile", "accurate"), "accurate")],
)
def test_profile_reaches_the_analyzer_and_status_export(
    controlled_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile_args: tuple[str, ...],
    expected: str,
) -> None:
    csv_path = _write_labels(tmp_path, "happy.wav,en,happy\n")
    status_path = tmp_path / "status.json"
    load = controlled_eval.UtteranceAnalyzer.load
    profiles: list[str] = []

    def capture(*, profile: str, **kwargs: object) -> object:
        profiles.append(profile)
        return load(profile=profile, **kwargs)

    monkeypatch.setattr(controlled_eval.UtteranceAnalyzer, "load", capture)
    args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--status-output",
        str(status_path),
    ]
    assert controlled_eval.main([*args, *profile_args]) == 0
    assert profiles == [expected]
    assert json.loads(status_path.read_bytes())["profile"] == expected
    assert _read_status(status_path)[0] == {"language": "en", "status": "recorded", "turns": 1}


@pytest.mark.parametrize("profile", ["unknown", "accurate-research"])
def test_invalid_profile_exits_two(profile: str) -> None:
    result = _run_eval("--csv", "absent.csv", "--profile", profile)
    assert result.returncode == 2
    assert "argument --profile: invalid choice" in result.stderr


@pytest.mark.parametrize(
    ("manifest", "language_args", "expected"),
    [
        ("recording,language,label\nhappy.wav,es,happy\nsad.wav,,sad\n", (), [("happy", "es")]),
        (
            "recording,language,label\nhappy.wav,es,happy\nsad.wav, ,sad\ncalm.wav,fr,calm\n",
            ("--language", "pt"),
            [("happy", "es"), ("sad", "pt")],
        ),
        ("recording,label\nhappy.wav,happy\n", ("--language", "pt"), [("happy", "pt")]),
    ],
    ids=("row-only", "default-and-row-override", "default-without-column"),
)
def test_language_hint_reaches_the_analyzer(
    controlled_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    manifest: str,
    language_args: tuple[str, ...],
    expected: list[tuple[str, str]],
) -> None:
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(manifest, encoding="utf-8")
    analyzer = controlled_eval.UtteranceAnalyzer.load()
    analyze = analyzer.analyze
    hints: list[tuple[str, str]] = []

    def capture(path: Path, *, language: str) -> object:
        hints.append((path.stem, language))
        return analyze(path, language=language)

    monkeypatch.setattr(analyzer, "analyze", capture)
    monkeypatch.setattr(controlled_eval.UtteranceAnalyzer, "load", lambda **kwargs: analyzer)
    assert (
        controlled_eval.main(["--csv", str(csv_path), "--audio-dir", str(tmp_path), *language_args])
        == 0
    )
    assert hints == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 60.0),
        ("120.5", 120.5),
        (str(MAX_WORKER_START_TIMEOUT_S), MAX_WORKER_START_TIMEOUT_S),
    ],
)
def test_worker_start_timeout_reaches_the_analyzer(
    controlled_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    value: str | None,
    expected: float,
) -> None:
    csv_path = _write_labels(tmp_path, "happy.wav,en,happy,,\n")
    load = controlled_eval.UtteranceAnalyzer.load
    timeouts: list[float] = []

    def capture(*, config: AnalysisConfig, **kwargs: object) -> object:
        timeouts.append(config.worker_start_timeout_s)
        return load(config=config, **kwargs)

    monkeypatch.setattr(controlled_eval.UtteranceAnalyzer, "load", capture)
    args = ["--csv", str(csv_path), "--audio-dir", str(tmp_path), "--bootstrap-samples", "1"]
    if value is not None:
        args.extend(["--worker-start-timeout", value])
    assert controlled_eval.main(args) == 0
    assert timeouts == [expected]


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "inf", "nan", "1e308", repr(math.nextafter(MAX_WORKER_START_TIMEOUT_S, math.inf))],
)
def test_worker_start_timeout_refuses_invalid_values(
    eval_module: ModuleType, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        eval_module.main(["--csv", "absent.csv", f"--worker-start-timeout={value}"])
    assert raised.value.code == 2
    assert (
        f"--worker-start-timeout takes seconds above 0 and at most {MAX_WORKER_START_TIMEOUT_S:g}"
        in capsys.readouterr().err
    )


def test_no_marker_leaks_to_stdout_stderr_or_output_file(
    tmp_path: Path, stand_in_model: Path
) -> None:
    """No path, filename, recording id, or raw cell text leaks on normal or error paths."""
    markers = [
        "LEAK_MARKER_MODEL_DIR_7f3a",
        "LEAK_MARKER_MODEL_FILE_8b2c",
        "LEAK_MARKER_AUDIO_DIR_1a9e",
        "LEAK_MARKER_CLIP_OK_2b8d",
        "LEAK_MARKER_CLIP_SILENT_3c7f",
        "LEAK_MARKER_CLIP_CORRUPT_5a1c",
        "LEAK_MARKER_CLIP_MISSING_4d6a",
        "LEAK_MARKER_CLIP_UNSURE_5e5b",
        "LEAK_MARKER_BAD_LABEL_6f4c",
        "LEAK_MARKER_BAD_LANG_7a3d",
        "LEAK_MARKER_CSV_FILE_8b2e",
        "LEAK_MARKER_OUT_FILE_9c1f",
        "LEAK_MARKER_STATUS_FILE_9c2f",
    ]
    audio_dir = tmp_path / "LEAK_MARKER_AUDIO_DIR_1a9e"
    ok_clip = write_wav(audio_dir / "LEAK_MARKER_CLIP_OK_2b8d.wav", tone(1.5))
    silent_clip = write_wav(audio_dir / "LEAK_MARKER_CLIP_SILENT_3c7f.wav", silence(1.5))
    corrupt_clip = audio_dir / "LEAK_MARKER_CLIP_CORRUPT_5a1c.wav"
    corrupt_clip.write_bytes(b"not a valid wav header")
    unsure_clip = write_wav(audio_dir / "LEAK_MARKER_CLIP_UNSURE_5e5b.wav", noise(1.5, seed=1))

    csv_path = tmp_path / "LEAK_MARKER_CSV_FILE_8b2e.csv"
    csv_path.write_text(
        "\n".join(
            [
                "recording,language,label,energy,pleasantness",
                f"{ok_clip},en,happy,high,pleasant",
                f"{silent_clip},en,sad,low,unpleasant",
                f"{corrupt_clip},en,fearful,high,unpleasant",
                "LEAK_MARKER_CLIP_MISSING_4d6a.wav,en,angry,high,unpleasant",
                f"{unsure_clip},en,unsure,,",
                "LEAK_MARKER_BAD_LABEL_6f4c.wav,en,LEAK_MARKER_BAD_LABEL_6f4c,,",
                "some_clip.wav,LEAK_MARKER_BAD_LANG_7a3d,happy,,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "LEAK_MARKER_OUT_FILE_9c1f.txt"
    status_path = tmp_path / "LEAK_MARKER_STATUS_FILE_9c2f.json"

    result = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--output",
        str(out_path),
        "--status-output",
        str(status_path),
    )
    assert result.returncode == 0, result.stderr
    assert out_path.is_file()
    report_text = out_path.read_text(encoding="utf-8")
    assert report_text == result.stdout
    assert "too few to conclude" in result.stdout
    assert "Invalid sheet rows: 2\n" in result.stdout
    assert "Unreadable recordings: 2\n" in result.stdout
    _read_status(status_path)

    combined = "\n".join(
        (result.stdout, result.stderr, report_text, status_path.read_text(encoding="utf-8"))
    )
    for marker in markers:
        assert marker not in combined, f"Marker leaked: {marker}"

    # Fatal error paths (missing CSV, missing model) must also leak no markers.
    missing_csv = tmp_path / "LEAK_MARKER_MISSING_CSV_0001.csv"
    err_csv = _run_eval(
        "--csv",
        str(missing_csv),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
    )
    assert err_csv.returncode != 0
    assert "LEAK_MARKER_MISSING_CSV_0001" not in (err_csv.stdout + err_csv.stderr)

    missing_model = tmp_path / "LEAK_MARKER_MISSING_MODEL_0002.pkl"
    err_model = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(missing_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
    )
    assert err_model.returncode != 0
    assert "LEAK_MARKER_MISSING_MODEL_0002" not in (err_model.stdout + err_model.stderr)

    corrupt_csv = tmp_path / "LEAK_MARKER_CORRUPT_CSV_0003.csv"
    corrupt_csv.write_bytes(b"\xff\xfeLEAK_MARKER_CORRUPT_CELL_0004,en,happy\n")
    err_corrupt = _run_eval(
        "--csv",
        str(corrupt_csv),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
    )
    assert err_corrupt.returncode != 0
    assert "LEAK_MARKER_CORRUPT_CSV_0003" not in (err_corrupt.stdout + err_corrupt.stderr)
    assert "LEAK_MARKER_CORRUPT_CELL_0004" not in (err_corrupt.stdout + err_corrupt.stderr)

    unwritable_out = tmp_path / "LEAK_MARKER_OUT_DIR_0005"
    unwritable_out.mkdir()
    err_out = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--output",
        str(unwritable_out),
    )
    assert err_out.returncode != 0
    assert "LEAK_MARKER_OUT_DIR_0005" not in (err_out.stdout + err_out.stderr)


def test_identical_inputs_produce_byte_identical_output(
    tmp_path: Path, stand_in_model: Path
) -> None:
    """Repeated runs with the same inputs and seed produce byte-identical output."""
    audio_dir = tmp_path / "audio"
    clip_a = write_wav(audio_dir / "a.wav", tone(1.2))
    clip_b = write_wav(audio_dir / "b.wav", noise(1.2, seed=2))
    clip_c = write_wav(audio_dir / "c.wav", tone(1.6))

    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(
        "\n".join(
            [
                "recording,language,label,energy,pleasantness",
                f"{clip_a.name},en,happy,high,pleasant",
                f"{clip_b.name},en,sad,low,unpleasant",
                f"{clip_c.name},es,calm,low,pleasant",
                f"{clip_a.name},es,unsure,,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_1 = tmp_path / "out1.txt"
    out_2 = tmp_path / "out2.txt"
    status_1 = tmp_path / "status1.json"
    status_2 = tmp_path / "status2.json"
    common_args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--seed",
        "42",
        "--bootstrap-samples",
        "500",
    ]
    run_1 = _run_eval(*common_args, "--output", str(out_1), "--status-output", str(status_1))
    run_2 = _run_eval(*common_args, "--output", str(out_2), "--status-output", str(status_2))

    assert run_1.returncode == 0, run_1.stderr
    assert run_2.returncode == 0, run_2.stderr
    assert run_1.stdout.encode("utf-8") == run_2.stdout.encode("utf-8")
    assert out_1.read_bytes() == out_2.read_bytes()
    _read_status(status_1)
    _read_status(status_2)
    assert status_1.read_bytes() == status_2.read_bytes()


@pytest.mark.parametrize(
    ("recordings", "expected_turns"),
    [
        ("calm.wav,pt,calm\nsad.wav,es,sad\nhappy.wav,en,happy\n", {"en": 1, "es": 1, "pt": 1}),
        (
            "happy.wav,en,happy\nsilent.wav,en,sad\nhappy.wav,en,unsure\nhappy.wav,es,unsure\n",
            {"en": 1, "es": 0, "pt": None},
        ),
        (
            "happy.wav,en,happy\nsilent.wav,es,sad\nhappy.wav,pt,invalid\n",
            {"en": 1, "es": 0, "pt": 0},
        ),
        ("happy.wav,en,happy\nmissing.wav,pt,calm\n", {"en": 1, "es": None, "pt": 0}),
    ],
    ids=("all-recorded", "unsure-only-and-absent", "no-reading-and-invalid", "missing-recording"),
)
def test_status_export_validates_against_benchmark_schema(
    tmp_path: Path,
    controlled_eval: ModuleType,
    recordings: str,
    expected_turns: dict[str, int | None],
) -> None:
    csv_path = _write_labels(tmp_path, recordings)
    status_path = tmp_path / "status.json"
    assert (
        controlled_eval.main(
            [
                "--csv",
                str(csv_path),
                "--audio-dir",
                str(tmp_path),
                "--status-output",
                str(status_path),
            ]
        )
        == 0
    )
    assert _read_status(status_path) == [
        {"language": lang, "status": "recorded" if turns else "not_recorded", "turns": turns}
        for lang, turns in expected_turns.items()
    ]


def test_wrong_audio_dir_fails_with_no_status(tmp_path: Path, stand_in_model: Path) -> None:
    audio_dir = tmp_path / "audio"
    for name in ("LEAK_MARKER_A.wav", "LEAK_MARKER_B.wav"):
        write_wav(audio_dir / name, tone(1.2))
    labels = _write_labels(tmp_path, "LEAK_MARKER_A.wav,pt,calm\nLEAK_MARKER_B.wav,pt,sad\n")
    status = tmp_path / "status.json"
    wrong_dir = tmp_path / "LEAK_MARKER_WRONG_DIR"
    wrong_dir.mkdir()
    result = _run_eval(
        "--csv",
        str(labels),
        "--audio-dir",
        str(wrong_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--status-output",
        str(status),
    )
    produced = _read_status(status) if status.exists() else None
    assert (result.returncode, produced) == (1, None)
    assert result.stdout == ""
    assert (
        result.stderr.splitlines()[-1]
        == "error: no recordings could be read (unreadable recordings: 2)."
    )
    assert "LEAK_MARKER" not in result.stderr


def test_sheet_errors_and_unreadable_recordings_are_counted_apart(
    tmp_path: Path, stand_in_model: Path
) -> None:
    audio_dir = tmp_path / "audio"
    write_wav(audio_dir / "good.wav", tone(1.2))
    faulty_rows = "bad-label.wav,en,not-a-label\nabsent.wav,en,sad\n"

    def run(rows: str) -> subprocess.CompletedProcess[str]:
        return _run_eval(
            "--csv",
            str(_write_labels(tmp_path, rows)),
            "--audio-dir",
            str(audio_dir),
            "--model",
            str(stand_in_model),
            "--allow-legacy-baseline",
            "--isolation",
            "inline",
        )

    mixed = run("good.wav,en,calm\n" + faulty_rows)
    assert mixed.returncode == 0, mixed.stderr
    assert "Invalid sheet rows: 1\n" in mixed.stdout
    assert "Unreadable recordings: 1\n" in mixed.stdout
    assert "Unreadable rows" not in mixed.stdout

    nothing_read = run(faulty_rows)
    assert nothing_read.returncode == 1
    assert (
        nothing_read.stderr.splitlines()[-1]
        == "error: no recordings could be read (unreadable recordings: 1)."
    )


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="requires /dev/full")
def test_stdout_write_failure_exits_one(tmp_path: Path, stand_in_model: Path) -> None:
    write_wav(tmp_path / "LEAK_MARKER.wav", tone(1.2))
    labels = _write_labels(tmp_path, "LEAK_MARKER.wav,en,calm\n")
    status = tmp_path / "status.json"
    with Path("/dev/full").open("wb") as stdout:
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--csv",
                str(labels),
                "--audio-dir",
                str(tmp_path),
                "--model",
                str(stand_in_model),
                "--allow-legacy-baseline",
                "--isolation",
                "inline",
                "--status-output",
                str(status),
            ],
            stdout=stdout,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    assert result.returncode == 1, result.stderr
    assert result.stderr.splitlines()[-1] == "error: could not write the report to stdout."
    assert not status.exists()


@pytest.mark.parametrize("rows", ["", "clip.wav,pt,invalid\n", "clip.wav,pt,unsure\n"])
def test_no_evaluated_turns_fails_without_status(
    tmp_path: Path, controlled_eval: ModuleType, capsys: pytest.CaptureFixture[str], rows: str
) -> None:
    csv_path = _write_labels(tmp_path, rows)
    status_path = tmp_path / "status.json"
    assert (
        controlled_eval.main(
            [
                "--csv",
                str(csv_path),
                "--audio-dir",
                str(tmp_path),
                "--status-output",
                str(status_path),
            ]
        )
        == 1
    )
    assert not status_path.exists()
    assert "no labelled turns to evaluate" in capsys.readouterr().err


def test_missing_audio_dir_fails_and_removes_previous_status(
    tmp_path: Path, controlled_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, "LEAK_MARKER/calm.wav,pt,calm\n")
    status_path = tmp_path / "status.json"
    args = ["--csv", str(csv_path), "--status-output", str(status_path)]
    assert controlled_eval.main([*args, "--audio-dir", str(tmp_path)]) == 0
    _read_status(status_path)
    capsys.readouterr()
    assert controlled_eval.main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "error: --audio-dir is required.\n"
    assert not status_path.exists()


@pytest.mark.parametrize("failure", ["csv", "analysis", "arguments", "report"])
def test_failed_rerun_removes_previous_status(
    tmp_path: Path, controlled_eval: ModuleType, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,pt,calm\n")
    status_path = tmp_path / "status.json"
    args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--status-output",
        str(status_path),
    ]
    assert controlled_eval.main(args) == 0
    _read_status(status_path)

    if failure == "csv":
        csv_path.write_text("invalid header\n", encoding="utf-8")
        assert controlled_eval.main(args) == 1
    elif failure == "analysis":
        analyzer = controlled_eval.UtteranceAnalyzer.load()

        def fail(*args: object, **kwargs: object) -> None:
            raise controlled_eval.AnalysisUsageError("synthetic analysis error")

        monkeypatch.setattr(analyzer, "analyze", fail)
        monkeypatch.setattr(controlled_eval.UtteranceAnalyzer, "load", lambda **kwargs: analyzer)
        with pytest.raises(controlled_eval.AnalysisUsageError):
            controlled_eval.main(args)
    elif failure == "arguments":
        with pytest.raises(SystemExit) as exc_info:
            controlled_eval.main([*args, "--profile", "invalid"])
        assert exc_info.value.code == 2
    else:
        assert controlled_eval.main([*args, "--output", str(tmp_path)]) == 1
    assert not status_path.exists()


@pytest.mark.parametrize("fail_replace", [False, True])
def test_status_is_atomically_published(
    tmp_path: Path,
    controlled_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_replace: bool,
) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,pt,calm\n")
    status_path = tmp_path / "LEAK_MARKER_STATUS.json"
    args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--status-output",
        str(status_path),
    ]
    replace = os.replace
    staged: list[Path] = []
    expected_failure = False

    def inspect_replace(src: Path, dst: Path) -> None:
        staged.append(src)
        assert dst == status_path
        assert src.parent == dst.parent
        assert src.name.startswith(".own-recordings-status.")
        assert "LEAK_MARKER" not in src.name
        assert not dst.exists()
        assert _read_status(src)[-1] == {"language": "pt", "status": "recorded", "turns": 1}
        if expected_failure:
            raise OSError("LEAK_MARKER_STATUS")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", inspect_replace)
    assert controlled_eval.main(args) == 0
    _read_status(status_path)
    capsys.readouterr()
    stale = staged.pop()
    stale.write_bytes(b'{"partial":')
    args_invalid = [*args, "--bootstrap-samples", "0"]
    assert controlled_eval.main(args_invalid) == 1
    assert not stale.exists()
    assert not status_path.exists()
    capsys.readouterr()

    expected_failure = fail_replace
    assert controlled_eval.main(args) == int(fail_replace)
    assert len(staged) == 1
    assert not staged[0].exists()
    assert status_path.exists() is not fail_replace
    if not fail_replace:
        _read_status(status_path)
    captured = capsys.readouterr()
    assert captured.err == (
        "error: could not write the benchmark status file.\n" if fail_replace else ""
    )


def test_status_permissions_follow_umask(tmp_path: Path, controlled_eval: ModuleType) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,pt,calm\n")
    status_path = tmp_path / "status.json"
    old_umask = os.umask(0o027)
    try:
        assert (
            controlled_eval.main(
                [
                    "--csv",
                    str(csv_path),
                    "--audio-dir",
                    str(tmp_path),
                    "--status-output",
                    str(status_path),
                ]
            )
            == 0
        )
    finally:
        os.umask(old_umask)
    _read_status(status_path)
    assert stat.S_IMODE(status_path.stat().st_mode) == 0o640


def test_status_path_cannot_delete_existing_recording(
    tmp_path: Path, controlled_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,pt,calm\n")
    clip = write_wav(tmp_path / "calm.wav", tone(1.2))
    original = clip.read_bytes()
    assert (
        controlled_eval.main(
            ["--csv", str(csv_path), "--audio-dir", str(tmp_path), "--status-output", str(clip)]
        )
        == 1
    )
    assert clip.read_bytes() == original
    assert capsys.readouterr().err == "error: could not clear the benchmark status file.\n"


def test_status_and_report_cannot_share_a_destination(
    tmp_path: Path, controlled_eval: ModuleType
) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,pt,calm\n")
    status_path = tmp_path / "status.json"
    args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--status-output",
        str(status_path),
    ]
    assert controlled_eval.main(args) == 0
    _read_status(status_path)
    assert controlled_eval.main([*args, "--output", str(status_path)]) == 1
    assert not status_path.exists()


def test_small_sample_notice_at_29_but_not_30(
    tmp_path: Path, controlled_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, "calm.wav,en,calm\n" * 29 + "calm.wav,es,calm\n" * 30)
    assert controlled_eval.main(["--csv", str(csv_path), "--audio-dir", str(tmp_path)]) == 0
    en, es = capsys.readouterr().out.split("Language: en\n")[1].split("Language: es\n")
    assert "scored: 29" in en and "too few to conclude" in en
    assert "scored: 30" in es and "too few to conclude" not in es


def test_mixed_report_separates_no_reading_unsure_and_scored(
    tmp_path: Path, controlled_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(
        tmp_path,
        "calm.wav,en,calm,low,pleasant\n" * 2
        + "happy.wav,en,calm,low,pleasant\n"
        + "calm.wav,en,happy,high,pleasant\n"
        + "silent.wav,en,calm,low,pleasant\n"
        + "calm.wav,en,unsure\n",
    )
    assert controlled_eval.main(["--csv", str(csv_path), "--audio-dir", str(tmp_path)]) == 0
    report = capsys.readouterr().out
    assert "Counts: total=6, scored: 4, unsure: 1, no_reading: 1" in report
    assert "Agreement: 50.0%" in report
    assert "UAR (over labels present): 33.3%" in report
    assert "No-reading share: 20.0% (1/5)" in report
    assert "No-reading statuses: silent=1" in report
    assert "Coarse energy agreement: 50.0% (2/4, 0 unmapped model predictions)" in report
    assert "Coarse pleasantness agreement: 100.0% (4/4, 0 unmapped model predictions)" in report


def test_bootstrap_uses_the_requested_seed(
    eval_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Make fresh, unseeded generators reproducible so the regression cannot pass by luck.
    rng = random.Random
    monkeypatch.setattr(eval_module.random, "Random", lambda seed=0: rng(seed))
    matches = [True] * 7 + [False] * 3
    assert eval_module._bootstrap_rate_ci(matches, seed=42, num_samples=40) == (0.7, 0.4, 0.9)


def test_default_worker_isolation_runs_without_leaking_markers(
    tmp_path: Path, stand_in_model: Path
) -> None:
    """Default worker-process isolation succeeds and leaks no recording markers."""
    audio_dir = tmp_path / "LEAK_WORKER_DIR_aa11"
    clip = write_wav(audio_dir / "LEAK_WORKER_CLIP_bb22.wav", tone(1.2))
    csv_path = tmp_path / "LEAK_WORKER_CSV_cc33.csv"
    csv_path.write_text(
        f"recording,language,label,energy,pleasantness\n{clip.name},pt,happy,high,pleasant\n",
        encoding="utf-8",
    )

    result = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--bootstrap-samples",
        "100",
    )
    assert result.returncode == 0, result.stderr
    assert "Language: pt" in result.stdout
    combined = result.stdout + "\n" + result.stderr
    for marker in ("LEAK_WORKER_DIR_aa11", "LEAK_WORKER_CLIP_bb22", "LEAK_WORKER_CSV_cc33"):
        assert marker not in combined


def test_metric_helpers_compute_expected_uar_ci_and_coarse_axes(eval_module: ModuleType) -> None:
    """Direct checks on UAR, bootstrap CI, confusion table, and coarse-axis mapping."""
    module = eval_module

    pairs = [
        module.ScoredPair("happy", "happy", "high", "pleasant"),
        module.ScoredPair("happy", "surprised", "high", "pleasant"),
        module.ScoredPair("sad", "sad", "low", "unpleasant"),
        module.ScoredPair("sad", "angry", "low", "unpleasant"),
    ]
    # happy recall = 1/2, sad recall = 1/2 => UAR = 0.5
    assert module._compute_uar(pairs) == pytest.approx(0.5)
    rate, low, high = module._bootstrap_rate_ci([True, False, True, False], seed=7, num_samples=500)
    assert rate == pytest.approx(0.5)
    assert 0.0 <= low <= rate <= high <= 1.0

    # Energy: happy->high (match), surprised->high (match), sad->low (match), angry->high (miss) => 3/4
    energy_line = module._format_coarse_axis(
        pairs,
        axis_name="energy",
        axis_map=module.ENERGY_AXIS_MAP,
        true_getter="energy",
    )
    assert "75.0% (3/4, 0 unmapped model predictions)" in energy_line

    # Pleasantness: happy->pleasant (match), surprised->None (unmapped), sad->unpleasant (match), angry->unpleasant (match) => 3/3
    pleasant_line = module._format_coarse_axis(
        pairs,
        axis_name="pleasantness",
        axis_map=module.PLEASANTNESS_AXIS_MAP,
        true_getter="pleasantness",
    )
    assert "100.0% (3/3, 1 unmapped model predictions)" in pleasant_line


def _manifest(*, policy: bool) -> ModelManifest:
    return ModelManifest(
        identity=ModelIdentity(
            profile="fast",
            model_id="stand-in",
            model_sha256="ab" * 32,
            label_set_id="ser-8",
            labels=LABELS,
        ),
        artifact_format="safe",
        training_audio=None,
        provenance=None,
        baseline=False,
        confidence_floor=0.55 if policy else None,
        proven_language_set_id="stand-in-en" if policy else None,
        proven_languages=("en",) if policy else None,
        calibration=(
            ModelCalibration("temperature", 1.5, "dev", 400, 0.12, 0.04) if policy else None
        ),
    )


def _ok(label: str, confidence: float) -> dict[str, object]:
    return {
        "status": "ok",
        "ser_version": "9.9.9",
        "top_label": label,
        "confidence": confidence,
        "audio": {"duration_s": 1.0},
    }


def _withheld(status: str, scores: dict[str, float]) -> dict[str, object]:
    return {
        "status": status,
        "ser_version": "9.9.9",
        "top_label": None,
        "confidence": None,
        "audio": {"duration_s": 1.0},
        "unaccepted_model_output": {
            "scores": scores,
            "confidence": max(scores.values()),
            "language": "en",
        },
    }


POLICY_RECORDS: dict[str, dict[str, object]] = {
    "a": _ok("happy", 0.85),
    "b": _ok("sad", 0.65),
    "c": _ok("calm", 0.6),
    "d": _withheld("low_confidence", {"calm": 0.2, "happy": 0.3, "sad": 0.5}),
    "e": _withheld("language_unproven", {"angry": 0.8, "calm": 0.2}),
    "f": {"status": "silent", "ser_version": "9.9.9", "top_label": None, "confidence": None},
}
POLICY_ROWS = (
    "a.wav,en,happy\nb.wav,en,happy\nc.wav,en,calm\nd.wav,en,sad\ne.wav,es,angry\nf.wav,es,calm\n"
)


@pytest.fixture
def policy_eval(eval_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    manifest = _manifest(policy=True)

    class Analyzer:
        model_manifest = manifest

        def __enter__(self) -> Analyzer:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def analyze(self, path: Path, *, language: str) -> dict[str, object]:
            return POLICY_RECORDS[path.stem]

    monkeypatch.setattr(eval_module.UtteranceAnalyzer, "load", lambda **kwargs: Analyzer())
    return eval_module


def _score_both(
    eval_module: ModuleType, truth: str, probabilities: dict[str, float]
) -> tuple[scoring.RowScore, object]:
    vector = {label: probabilities.get(label, 0.0) for label in LABELS}
    observed: PredictionRow = {
        "dataset": "fixture",
        "sample_id": "row",
        "outcome": "returned",
        "status": "ok",
        "error": None,
        "probabilities": {label: repr(p) for label, p in vector.items()},
    }
    prediction = min(vector, key=lambda name: (-vector[name], name))
    return (
        scoring.score_row(truth, observed, LABELS, LABELS),
        eval_module.Reading(truth, prediction, vector[prediction], accepted=True),
    )


def test_calibration_equals_benchmark_when_no_renormalisation_moves_a_confidence(
    eval_module: ModuleType,
) -> None:
    """Thousandths summing to exactly 1 over all model labels, every label scored.

    The benchmark divides each top probability by the sum over the scored labels. With the
    scored set equal to the model's labels and decimal texts that sum to exactly 1, that
    divisor is 1, so its confidence equals the reported one and the two bases coincide.
    """
    rng = random.Random(3)
    readings = []
    bench_rows = []
    tops = [None] * 200 + [600, 700, 1000, 100, 999]
    for top in tops:
        if top is None:
            weights = [rng.random() ** 3 for _ in LABELS]
            values = [int(1000 * w / sum(weights)) for w in weights]
            values[0] += 1000 - sum(values)
        else:
            values = [top] + [0] * (len(LABELS) - 1)
            values[1] = 1000 - top
        probabilities = {label: value / 1000 for label, value in zip(LABELS, values, strict=True)}
        bench_row, reading = _score_both(eval_module, rng.choice(LABELS), probabilities)
        bench_rows.append(bench_row)
        readings.append(reading)

    metrics = scoring.compute_metrics(scoring.tally(bench_rows, LABELS), LABELS)
    assert metrics is not None
    ece, bins = eval_module._calibration(readings)
    assert ece == metrics.ece
    assert [(b.bin, b.count, b.accuracy, b.confidence) for b in bins] == [
        (b.bin, b.count, b.accuracy, b.confidence) for b in metrics.bins
    ]
    empty_ece, empty_bins = eval_module._calibration([])
    assert empty_ece is None
    assert [b.count for b in empty_bins] == [0] * 10


def test_calibration_differs_from_benchmark_when_renormalisation_crosses_a_bin_edge(
    eval_module: ModuleType,
) -> None:
    """A reported 0.5 whose scores sum to just over 1 drops into bin 5 in the benchmark."""
    rows = [
        _score_both(
            eval_module,
            "angry",
            {"angry": 0.5, "calm": 0.49999999999999994, "disgust": 0.00000000000000011},
        )
    ]
    for index in range(1, len(LABELS)):
        rows.append(
            _score_both(
                eval_module,
                LABELS[index],
                {
                    LABELS[(index + 1) % len(LABELS)]: 0.49,
                    LABELS[(index + 2) % len(LABELS)]: 0.48,
                    LABELS[(index + 3) % len(LABELS)]: 0.03,
                },
            )
        )
    metrics = scoring.compute_metrics(scoring.tally([row for row, _ in rows], LABELS), LABELS)
    assert metrics is not None
    ece, bins = eval_module._calibration([reading for _, reading in rows])
    assert ece == Fraction(393, 800)
    assert float(ece) == 0.49125
    assert metrics.ece is not None and round(float(metrics.ece), 5) == 0.36625
    assert [b.count for b in bins][4:6] == [7, 1]
    assert [b.count for b in metrics.bins][4:6] == [8, 0]


def test_default_report_is_unchanged_without_new_options(
    tmp_path: Path, policy_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    assert policy_eval.main(["--csv", str(csv_path), "--audio-dir", str(tmp_path)]) == 0
    report = capsys.readouterr().out
    assert report.splitlines()[:5] == [
        "Own-Recordings Evaluation Report",
        "Profile: fast",
        "Model ID: stand-in",
        "Invalid sheet rows: 0",
        "Unreadable recordings: 0",
    ]
    for added in ("SHA-256", "Calibration", "ECE", "floor", "All languages", "SER version"):
        assert added not in report


def test_calibration_report_scores_raw_readings_and_model_floor(
    tmp_path: Path, policy_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    args = ["--csv", str(csv_path), "--audio-dir", str(tmp_path), "--calibration"]
    assert policy_eval.main(args) == 0
    report = capsys.readouterr().out
    head, rest = report.split("\nLanguage: en\n")
    en, rest = rest.split("\nLanguage: es\n")
    es, overall = rest.split("\nAll languages\n")
    assert head.splitlines()[5:] == [
        f"Model SHA-256: {'ab' * 32}",
        "Label set: ser-8",
        "SER version: 9.9.9",
        "Confidence floor: 0.55",
        "Proven languages: en (set stand-in-en)",
        "Calibration: method=temperature, temperature=1.5, fitted_on=dev, n_samples=400,"
        " pre_ece=0.12, post_ece=0.04",
    ]
    calibration = en.split("  Calibration over ", 1)[1]
    assert calibration.splitlines() == [
        "3 scored readings",
        "  Notice: fewer than 50 readings; indicative only",
        "  ECE (10 equal-width bins): 0.133",
        "    [0.0, 0.1): 0 readings",
        "    [0.1, 0.2): 0 readings",
        "    [0.2, 0.3): 0 readings",
        "    [0.3, 0.4): 0 readings",
        "    [0.4, 0.5): 0 readings",
        "    [0.5, 0.6): 0 readings",
        "    [0.6, 0.7): 2 readings, accuracy 50.0%, mean confidence 62.5%",
        "    [0.7, 0.8): 0 readings",
        "    [0.8, 0.9): 1 readings, accuracy 100.0%, mean confidence 85.0%",
        "    [0.9, 1.0]: 0 readings",
        "  Confidence-floor sweep over 4 model readings, before the model's policy withholds any",
        "  Notice: fewer than 50 readings; indicative only",
        "    floor 0.5: kept 4/4 (100.0%), accuracy 75.0%, UAR 83.3% (indicative only: 4 kept)",
        "    floor 0.55 (model's floor): kept 3/4 (75.0%), accuracy 66.7%, UAR 75.0%"
        " (indicative only: 3 kept)",
        "    floor 0.6: kept 3/4 (75.0%), accuracy 66.7%, UAR 75.0% (indicative only: 3 kept)",
        "    floor 0.7: kept 1/4 (25.0%), accuracy 100.0%, UAR 100.0% (indicative only: 1 kept)",
        "    floor 0.8: kept 1/4 (25.0%), accuracy 100.0%, UAR 100.0% (indicative only: 1 kept)",
        "    floor 0.9: kept 0/4 (0.0%), accuracy not enough data, UAR not enough data",
        "  Labels: the sheet covers 3 of the model's 8 labels. Confidence is the reported top"
        " score over all 8;",
        "  ECE divides by scored readings, the share kept by all model readings, and UAR"
        " averages recall over the sheet's labels among the kept readings.",
    ]
    es_calibration = es.split("  Calibration over ", 1)[1].splitlines()
    assert es_calibration[0] == "0 scored readings: not enough data"
    assert es_calibration[1:4] == [
        "  Confidence-floor sweep over 1 model readings, before the model's policy withholds any",
        "  Notice: fewer than 50 readings; indicative only",
        "    floor 0.5: kept 1/1 (100.0%), accuracy 100.0%, UAR 100.0% (indicative only: 1 kept)",
    ]
    assert "ECE (10" not in es
    assert overall.splitlines()[:3] == [
        "  Calibration over 3 scored readings",
        "  Notice: fewer than 50 readings; indicative only",
        "  ECE (10 equal-width bins): 0.133",
    ]
    assert "Confidence-floor sweep over 5 model readings" in overall


def test_identity_without_policy_or_calibration(
    eval_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = eval_module._model_identity(_manifest(policy=False), ser_version=None)
    assert identity["calibration"] is None
    assert identity["confidence_floor"] is None
    lines = eval_module._format_identity(identity)
    assert lines[-4:] == [
        "SER version: unknown",
        "Confidence floor: none declared",
        "Proven languages: none declared",
        "Calibration: none recorded",
    ]
    assert eval_module._floors(None) == (
        (0.5, False),
        (0.6, False),
        (0.7, False),
        (0.8, False),
        (0.9, False),
    )
    assert eval_module._floors(0.7) == (
        (0.5, False),
        (0.6, False),
        (0.7, True),
        (0.8, False),
        (0.9, False),
    )


@pytest.mark.parametrize(("count", "notice"), [(49, True), (50, False)])
def test_calibration_notice_below_fifty_readings(
    eval_module: ModuleType, count: int, notice: bool
) -> None:
    readings = [eval_module.Reading("calm", "calm", 0.75, accepted=True)] * count
    lines = eval_module._format_calibration(
        readings, floors=eval_module._floors(None), model_labels=LABELS
    )
    assert lines[0] == f"  Calibration over {count} scored readings"
    assert ("  Notice: fewer than 50 readings; indicative only" in lines) is notice
    assert "  ECE (10 equal-width bins): 0.250" in lines


def test_floor_keeping_fewer_than_fifty_marks_its_figures_indicative(
    eval_module: ModuleType,
) -> None:
    readings = [eval_module.Reading("calm", "calm", 0.95, accepted=True)] + [
        eval_module.Reading("calm", "sad", 0.75, accepted=True)
    ] * 49
    floors = eval_module._floors(None)
    lines = eval_module._format_calibration(readings, floors=floors, model_labels=["calm"])
    assert "  Notice: fewer than 50 readings; indicative only" not in lines
    assert "    floor 0.5: kept 50/50 (100.0%), accuracy 2.0%, UAR 2.0%" in lines
    assert (
        "    floor 0.9: kept 1/50 (2.0%), accuracy 100.0%, UAR 100.0% (indicative only: 1 kept)"
        in lines
    )
    assert not any(line.startswith("  Labels:") for line in lines)
    sweep = eval_module._calibration_json(readings, floors, ["calm"])["floor_sweep"]
    assert sweep["indicative_only"] is False
    assert [(f["kept"], f["indicative_only"]) for f in sweep["floors"]] == [
        (50, False),
        (50, False),
        (50, False),
        (1, True),
        (1, True),
    ]
    assert sweep["floors"][-1]["share"] == 0.02


def test_json_report_is_aggregate_and_serialises_calibration(
    tmp_path: Path, policy_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    json_path = tmp_path / "report.json"
    args = ["--csv", str(csv_path), "--audio-dir", str(tmp_path), "--json-output", str(json_path)]
    assert policy_eval.main(args) == 0
    assert "ECE" not in capsys.readouterr().out
    report = json.loads(json_path.read_bytes())
    assert report["schema"] == "ser.own-recordings.report/v1"
    assert report["profile"] == "fast"
    assert report["model"] == {
        "profile": "fast",
        "model_id": "stand-in",
        "model_sha256": "ab" * 32,
        "label_set_id": "ser-8",
        "labels": list(LABELS),
        "baseline": False,
        "ser_version": "9.9.9",
        "confidence_floor": 0.55,
        "proven_language_set_id": "stand-in-en",
        "proven_languages": ["en"],
        "calibration": {
            "method": "temperature",
            "temperature": 1.5,
            "fitted_on": "dev",
            "n_samples": 400,
            "pre_ece": 0.12,
            "post_ece": 0.04,
        },
    }
    assert (report["invalid_sheet_rows"], report["unreadable_recordings"]) == (0, 0)
    en, es = report["languages"]
    assert {key: en[key] for key in ("language", "rows", "scored", "unsure", "no_reading")} == {
        "language": "en",
        "rows": 4,
        "scored": 3,
        "unsure": 0,
        "no_reading": 1,
    }
    assert en["agreement"] == pytest.approx(2 / 3)
    assert en["uar"] == pytest.approx(0.75)
    assert en["calibration"]["readings"] == 3
    assert en["calibration"]["indicative_only"] is True
    assert en["calibration"]["ece"] == pytest.approx(0.4 / 3)
    assert [b["count"] for b in en["calibration"]["bins"]] == [0, 0, 0, 0, 0, 0, 2, 0, 1, 0]
    assert en["calibration"]["bins"][6] == {
        "lower": 0.6,
        "upper": 0.7,
        "count": 2,
        "accuracy": 0.5,
        "mean_confidence": pytest.approx(0.625),
    }
    assert en["calibration"]["bins"][0]["accuracy"] is None
    sweep = en["floor_sweep"]
    assert (sweep["readings"], sweep["indicative_only"]) == (4, True)
    assert sweep["floors"][1] == {
        "floor": 0.55,
        "model_floor": True,
        "kept": 3,
        "share": 0.75,
        "accuracy": pytest.approx(2 / 3),
        "uar": 0.75,
        "indicative_only": True,
    }
    assert sweep["floors"][-1] == {
        "floor": 0.9,
        "model_floor": False,
        "kept": 0,
        "share": 0.0,
        "accuracy": None,
        "uar": None,
        "indicative_only": False,
    }
    assert en["labels"] == {"model": 8, "sheet_present": 3}
    assert (es["scored"], es["agreement"], es["uar"]) == (0, None, None)
    assert (es["calibration"]["readings"], es["calibration"]["ece"]) == (0, None)
    assert es["floor_sweep"]["readings"] == 1
    assert report["overall"]["calibration"]["readings"] == 3
    assert report["overall"]["floor_sweep"]["readings"] == 5


def test_json_report_refuses_foreign_files_and_shared_destinations(
    tmp_path: Path, policy_eval: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    original = csv_path.read_bytes()
    args = ["--csv", str(csv_path), "--audio-dir", str(tmp_path)]
    assert policy_eval.main([*args, "--json-output", str(csv_path)]) == 1
    assert csv_path.read_bytes() == original
    assert capsys.readouterr().err == "error: could not clear the JSON report file.\n"

    json_path = tmp_path / "report.json"
    status_path = tmp_path / "status.json"
    for other, error in (
        ("--output", "--json-output must differ from --output and --status-output."),
        ("--status-output", "could not clear the benchmark status file."),
    ):
        assert policy_eval.main([*args, "--json-output", str(json_path)]) == 0
        capsys.readouterr()
        assert (
            policy_eval.main([*args, "--json-output", str(json_path), other, str(json_path)]) == 1
        )
        assert capsys.readouterr().err == f"error: {error}\n"
        assert not json_path.exists()

    assert policy_eval.main([*args, "--status-output", str(status_path)]) == 0
    capsys.readouterr()
    assert (
        policy_eval.main(
            [*args, "--status-output", str(status_path), "--json-output", str(status_path)]
        )
        == 1
    )
    assert capsys.readouterr().err == (
        "error: --json-output must differ from --output and --status-output.\n"
    )
    assert not status_path.exists()


@pytest.mark.parametrize("failure", ["csv", "arguments", "report", "status"])
def test_failed_rerun_removes_previous_json_report(
    tmp_path: Path, policy_eval: ModuleType, failure: str
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    json_path = tmp_path / "report.json"
    args = ["--csv", str(csv_path), "--audio-dir", str(tmp_path), "--json-output", str(json_path)]
    assert policy_eval.main(args) == 0
    assert json_path.exists()
    if failure == "csv":
        csv_path.write_text("invalid header\n", encoding="utf-8")
        assert policy_eval.main(args) == 1
    elif failure == "arguments":
        with pytest.raises(SystemExit):
            policy_eval.main([*args, "--profile", "invalid"])
    elif failure == "report":
        assert policy_eval.main([*args, "--output", str(tmp_path)]) == 1
    else:
        assert policy_eval.main([*args, "--status-output", str(csv_path)]) == 1
    assert not json_path.exists()


@pytest.mark.parametrize("fail", [None, "report", "status"])
def test_exports_are_published_together_or_not_at_all(
    tmp_path: Path,
    policy_eval: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail: str | None,
) -> None:
    csv_path = _write_labels(tmp_path, POLICY_ROWS)
    json_path = tmp_path / "LEAK_MARKER_REPORT.json"
    status_path = tmp_path / "status.json"
    args = [
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--json-output",
        str(json_path),
        "--status-output",
        str(status_path),
    ]
    replace = os.replace
    staged: list[Path] = []

    def inspect_replace(src: Path, dst: Path) -> None:
        staged.append(src)
        kind = "report" if dst == json_path else "status"
        assert src.parent == dst.parent
        assert src.name.startswith(f".own-recordings-{kind}.")
        assert "LEAK_MARKER" not in src.name
        assert len(list(tmp_path.glob(".own-recordings-*.tmp"))) == 2 - len(staged) + 1
        if kind == "report":
            assert json.loads(src.read_bytes())["schema"] == "ser.own-recordings.report/v1"
        if kind == fail:
            raise OSError("LEAK_MARKER_EXPORT")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", inspect_replace)
    assert policy_eval.main(args) == int(fail is not None)
    assert len(staged) == (1 if fail == "report" else 2)
    assert not list(tmp_path.glob(".own-recordings-*.tmp"))
    assert json_path.exists() is (fail is None)
    assert status_path.exists() is (fail is None)
    assert (
        capsys.readouterr().err
        == {
            None: "",
            "report": "error: could not write the JSON report.\n",
            "status": "error: could not write the benchmark status file.\n",
        }[fail]
    )


def test_calibration_options_leak_no_markers(tmp_path: Path, stand_in_model: Path) -> None:
    audio_dir = tmp_path / "LEAK_MARKER_AUDIO_DIR_c4d1"
    clip = write_wav(audio_dir / "LEAK_MARKER_CLIP_e5f2.wav", tone(1.2))
    silent_clip = write_wav(audio_dir / "LEAK_MARKER_SILENT_a6b3.wav", silence(1.2))
    csv_path = tmp_path / "LEAK_MARKER_CSV_d7c4.csv"
    csv_path.write_text(
        "recording,language,label\n"
        f"{clip.name},en,happy\n{silent_clip.name},en,sad\nLEAK_MARKER_MISSING_b8e5.wav,es,calm\n",
        encoding="utf-8",
    )
    json_path = tmp_path / "LEAK_MARKER_JSON_f9a6.json"
    result = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(audio_dir),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--bootstrap-samples",
        "50",
        "--calibration",
        "--json-output",
        str(json_path),
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(json_path.read_bytes())
    assert report["model"]["baseline"] is True
    assert report["model"]["calibration"] is None
    assert report["overall"]["calibration"]["readings"] == 1
    assert "Calibration: none recorded" in result.stdout
    assert "ECE (10 equal-width bins): " in result.stdout
    combined = "\n".join((result.stdout, result.stderr, json_path.read_text(encoding="utf-8")))
    assert "LEAK_MARKER" not in combined


def test_help_documents_calibration_options() -> None:
    result = _run_eval("--help")
    assert result.returncode == 0, result.stderr
    help_text = " ".join(result.stdout.split())
    assert "--calibration" in help_text
    assert "--json-output JSON_OUTPUT" in help_text
    assert "Calibration report (--calibration, --json-output):" in result.stdout
