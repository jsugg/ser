"""Contracts for the locked handcrafted reference generator."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.suites.unit.utils._handcrafted_v3_signals import pcm_sha256, signals


@pytest.mark.parametrize(
    ("issue", "diagnostic"),
    [
        ("platform", "Linux x86_64"),
        ("missing", "Missing locked numerical dependency: soxr"),
        ("changed", "soxr is 0.0.0"),
        ("candidate", "F 1e-5"),
        ("hash", "PCM SHA-256"),
    ],
)
def test_v3_fixture_generator_refuses_unpinned_environment(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    issue: str,
    diagnostic: str,
) -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        monkeypatch.setenv(name, os.environ.get(name, "1"))
    workflows = repo_root / "scripts/workflows"
    monkeypatch.syspath_prepend(str(workflows))
    generator = runpy.run_path(str(workflows / "generate_handcrafted_v3_vectors.py"))
    main = generator["main"]
    globals_ = main.__globals__
    output = tmp_path / "vectors.json"
    output.write_text("existing\n", encoding="utf-8")
    monkeypatch.setitem(globals_, "OUTPUT", output)
    oracle = tmp_path / "oracle.json"
    oracle.write_text(
        json.dumps(
            {
                key: {
                    "F 1e-4" if issue == "candidate" else "F 1e-5": {
                        "input_sha256": "0" * 64 if issue == "hash" else pcm_sha256(pcm),
                        "features": [0.0] * 193,
                    }
                }
                for key, _, _, pcm in signals()
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["generator", "--write", "--oracle", str(oracle)])

    if issue == "platform":
        monkeypatch.setattr(platform, "system", lambda: "Darwin")
        monkeypatch.setattr(sys, "version_info", (3, 12))
    elif issue == "changed":
        monkeypatch.setattr(platform, "system", lambda: "Linux")
        monkeypatch.setattr(platform, "machine", lambda: "x86_64")
        monkeypatch.setattr(sys, "version_info", (3, 12, 0))
        fake = SimpleNamespace(metadata={"Name": "soxr"}, version="0.0.0")
        monkeypatch.setattr(md, "distributions", lambda: [fake])
    else:
        monkeypatch.setitem(globals_, "check_locked_environment", lambda: None)
        if issue == "missing":
            version = md.version

            def missing(name: str) -> str:
                if name == "soxr":
                    raise md.PackageNotFoundError(name)
                return version(name)

            monkeypatch.setattr(md, "version", missing)

    with pytest.raises(SystemExit, match=diagnostic):
        main()
    assert output.read_text(encoding="utf-8") == "existing\n"
    assert sorted(file.name for file in tmp_path.iterdir()) == ["oracle.json", "vectors.json"]


@pytest.mark.parametrize(
    "difference", [5.7e-14, 2e-9], ids=["within-tolerance", "outside-tolerance"]
)
def test_v3_fixture_verify_reports_and_enforces_group_tolerances(
    repo_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    difference: float,
) -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        monkeypatch.setenv(name, os.environ.get(name, "1"))
    workflows = repo_root / "scripts/workflows"
    monkeypatch.syspath_prepend(str(workflows))
    main = runpy.run_path(str(workflows / "generate_handcrafted_v3_vectors.py"))["main"]
    globals_ = main.__globals__
    output = tmp_path / "vectors.json"
    monkeypatch.setitem(globals_, "OUTPUT", output)
    monkeypatch.setitem(globals_, "check_locked_environment", lambda: None)
    monkeypatch.setitem(globals_, "numerical_versions", dict)
    monkeypatch.setattr(sys, "argv", ["generator", "--verify"])

    features = [0.0] * 193
    record = {
        "candidate": "F 1e-5",
        "dependencies": {},
        "signals": {
            "8000-tonal-0": {"rate": 8000, "seed": 0, "pcm_sha256": "0" * 64, "features": features}
        },
    }
    saved = json.dumps(record).encode()
    output.write_bytes(saved)
    features[180] = difference
    monkeypatch.setitem(globals_, "build", lambda *_args: json.dumps(record).encode())

    if difference <= 1e-9:
        main()
    else:
        with pytest.raises(SystemExit, match="exceeds 1e-09"):
            main()
    maxima = {
        name: float(value)
        for name, value in (
            line.split(": ") for line in capsys.readouterr().out.splitlines() if ": " in line
        )
    }
    assert maxima == {
        "mfcc": 0.0,
        "chroma": 0.0,
        "mel": 0.0,
        "contrast": difference,
        "tonnetz": 0.0,
    }
    assert output.read_bytes() == saved
