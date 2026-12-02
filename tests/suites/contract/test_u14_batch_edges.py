"""Batch policy and deterministic resume edge cases."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import cast

from tests.suites.contract._audio import write_wav
from tests.suites.contract._support import (
    batch_rows,
    clean_environment,
    samples_of,
    ser_command,
    write_manifest,
)
from tests.suites.contract.test_u15_calibration_contract import calibrated_model


def test_calibrated_policy_batch_resumes_and_honours_row_languages(tmp_path: Path) -> None:
    model = calibrated_model(tmp_path / "model.ser", floor=0.99, languages=("en",))
    paths = [write_wav(tmp_path / f"{index}.wav", samples_of(1.0)) for index in range(3)]
    manifest = write_manifest(
        tmp_path / "in.jsonl",
        [
            {"id": "low", "path": str(paths[0]), "language": "en"},
            {"id": "unproven", "path": str(paths[1]), "language": "es"},
            {"id": "default", "path": str(paths[2])},
        ],
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "rows.jsonl"
    command = ser_command(
        "analyze",
        "--manifest",
        str(manifest),
        "--out",
        str(out),
        "--model",
        str(model),
        "--language",
        "en",
    )
    env = clean_environment()
    first = subprocess.run(command, env=env, capture_output=True, timeout=120)
    assert first.returncode == 0, first.stderr[-500:]
    complete = out.read_bytes()
    rows = batch_rows(out)
    assert [record["status"] for _, record in rows] == [
        "low_confidence",
        "language_unproven",
        "low_confidence",
    ]
    withheld = cast(dict[str, object], rows[2][1]["unaccepted_model_output"])
    assert withheld["language"] == "en"

    out.write_bytes(b"".join(complete.splitlines(keepends=True)[:1]))
    resumed = subprocess.run(command, env=env, capture_output=True, timeout=120)
    assert resumed.returncode == 0, resumed.stderr[-500:]
    assert [row_id for row_id, _ in batch_rows(out)] == ["low", "unproven", "default"]

    def normalized(data: bytes) -> list[dict[str, object]]:
        return [
            {
                **(row := json.loads(line)),
                "record": {
                    key: value for key, value in row["record"].items() if key != "timing_ms"
                },
            }
            for line in data.splitlines()
        ]

    assert normalized(out.read_bytes()) == normalized(complete)
