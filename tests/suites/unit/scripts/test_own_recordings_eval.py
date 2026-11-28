"""Tests for scripts/own_recordings_eval.py and its companion CSV template."""

from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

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

from ser._internal.features.feature_extractor import extract_feature_from_signal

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


def test_template_and_help_document_usage_and_coarse_mapping() -> None:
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
    heading = "How to fill scripts/own_recordings_template.csv:\n"
    assert heading in help_text
    instructions = help_text.split(heading, 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(instructions) == 10
    assert all(line.lstrip().startswith(f"{i}. ") for i, line in enumerate(instructions, start=1))
    assert "high: angry, disgust, fearful, happy, surprised" in help_text
    assert "low:  calm, neutral, sad" in help_text
    assert "pleasant:   calm, happy" in help_text
    assert "unpleasant: angry, disgust, fearful, sad" in help_text
    assert "unmapped (excluded from pleasantness agreement): neutral, surprised" in help_text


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
    assert "unreadable rows: 2" in result.stdout.lower()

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
    assert status_1.read_bytes() == status_2.read_bytes()


@pytest.mark.parametrize(
    ("recordings", "expected_turns"),
    [
        ("clip.wav,pt,calm\nclip.wav,es,sad\nclip.wav,en,happy\n", (1, 1, 1)),
        ("clip.wav,en,happy\nclip.wav,en,unsure\nmissing.wav,es,sad\n", (1, 0, None)),
    ],
    ids=("all-recorded", "recorded-zero-and-unknown"),
)
def test_status_export_validates_against_benchmark_schema(
    tmp_path: Path,
    stand_in_model: Path,
    recordings: str,
    expected_turns: tuple[int | None, ...],
) -> None:
    write_wav(tmp_path / "clip.wav", tone(1.5))
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text(f"recording,language,label\n{recordings}", encoding="utf-8")
    status_path = tmp_path / "status.json"
    result = _run_eval(
        "--csv",
        str(csv_path),
        "--audio-dir",
        str(tmp_path),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--status-output",
        str(status_path),
    )
    assert result.returncode == 0, result.stderr
    assert "too few to conclude" in result.stdout
    schema = json.loads(STATUS_SCHEMA_PATH.read_bytes())
    assert not unsupported_keywords(schema)
    status = json.loads(status_path.read_bytes())
    assert not validate(status, schema)
    assert status["languages"] == [
        {"language": lang, "status": "recorded" if turns else "not_recorded", "turns": turns}
        for lang, turns in zip(("en", "es", "pt"), expected_turns, strict=True)
    ]
    assert all(
        entry["turns"] is None or type(entry["turns"]) is int for entry in status["languages"]
    )


def test_status_write_error_does_not_echo_output_path(tmp_path: Path, stand_in_model: Path) -> None:
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("recording,language,label\n", encoding="utf-8")
    status_path = tmp_path / "LEAK_MARKER_STATUS_DIRECTORY"
    status_path.mkdir()
    result = _run_eval(
        "--csv",
        str(csv_path),
        "--model",
        str(stand_in_model),
        "--allow-legacy-baseline",
        "--isolation",
        "inline",
        "--status-output",
        str(status_path),
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.splitlines()[-1] == "error: could not write the benchmark status file."
    assert status_path.name not in result.stderr


def test_thirty_scored_rows_omits_small_sample_notice(tmp_path: Path, stand_in_model: Path) -> None:
    """A language with at least 30 scored rows does not print 'too few to conclude'."""
    audio_dir = tmp_path / "audio"
    clip = write_wav(audio_dir / "clip.wav", tone(1.0))

    lines = ["recording,language,label,energy,pleasantness"]
    for idx in range(30):
        label = LABELS[idx % len(LABELS)]
        lines.append(f"{clip.name},en,{label},high,pleasant")
    lines.append(f"{clip.name},en,unsure,,")
    csv_path = tmp_path / "thirty.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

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
        "200",
    )
    assert result.returncode == 0, result.stderr
    assert "too few to conclude" not in result.stdout
    assert "scored: 30" in result.stdout.lower()
    assert "unsure: 1" in result.stdout.lower()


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


def test_metric_helpers_compute_expected_uar_ci_and_coarse_axes() -> None:
    """Direct checks on UAR, bootstrap CI, confusion table, and coarse-axis mapping."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("own_recordings_eval", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["own_recordings_eval"] = module
    spec.loader.exec_module(module)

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
