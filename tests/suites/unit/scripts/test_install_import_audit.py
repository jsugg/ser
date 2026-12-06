"""The import audit shared by the clean-install checks, and the medium ONNX stand-in writer."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
WORKFLOWS = REPO_ROOT / "scripts" / "workflows"
INSTALL_CHECKS = ("check_core_install.sh", "check_medium_onnx_install.sh")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, WORKFLOWS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_import_audit = _load("check_import_audit")

CLEAN_LOG = [
    "10 1 probe start ",
    "11 10 subprocess start ",
    "12 10 spawn-child start ",
    "12 10 analysis-worker identified ",
]


def test_a_clean_log_with_a_worker_of_the_probe_passes() -> None:
    assert check_import_audit.problems(CLEAN_LOG, ["probe"], "probe") == []
    assert check_import_audit.audited(CLEAN_LOG) == [
        "probe 10",
        "subprocess 11",
        "spawn-child 12",
    ]


@pytest.mark.parametrize(
    ("log", "processes", "worker_of", "problem"),
    [
        (
            [*CLEAN_LOG, "12 10 analysis-worker import torch import-statement"],
            ["probe"],
            "probe",
            "heavy module torch imported by the analysis-worker process 12"
            " (parent 10, via import-statement)",
        ),
        (
            [*CLEAN_LOG, "10 1 probe import transformers.models importlib.import_module"],
            ["probe"],
            "probe",
            "heavy module transformers.models imported by the probe process 10"
            " (parent 1, via importlib.import_module)",
        ),
        (CLEAN_LOG, ["probe", "doctor"], None, "the doctor process did not start"),
        (CLEAN_LOG[:2], ["probe"], "probe", "no analysis worker of the probe process"),
        (
            ["10 1 probe start ", "20 1 doctor start ", "12 20 analysis-worker identified "],
            ["probe"],
            "probe",
            "no analysis worker of the probe process",
        ),
        ([], ["probe"], None, "the probe process did not start"),
    ],
    ids=[
        "worker-imports-torch",
        "probe-imports-transformers",
        "process-missing",
        "no-worker",
        "worker-of-another-process",
        "empty-log",
    ],
)
def test_the_log_check_names_each_problem(
    log: list[str], processes: list[str], worker_of: str | None, problem: str
) -> None:
    found = check_import_audit.problems(log, processes, worker_of)
    assert any(problem in line for line in found), found


def test_the_log_check_exits_1_and_reports_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "imports.log"
    log.write_text("\n".join([*CLEAN_LOG, "12 10 analysis-worker import torch x"]) + "\n")

    assert check_import_audit.main([str(log), "--process", "probe", "--worker-of", "probe"]) == 1
    captured = capsys.readouterr()
    assert "audited processes: probe 10, subprocess 11, spawn-child 12" in captured.out
    assert "heavy module torch imported by the analysis-worker process 12" in captured.err
    assert check_import_audit.main([str(tmp_path / "absent.log"), "--process", "probe"]) == 1


def _audited_run(tmp_path: Path, code: str, **env: str) -> list[str]:
    """Runs ``code`` in a fresh interpreter whose site loads the audit as the checks do."""
    site = tmp_path / "site"
    site.mkdir()
    shutil.copy(WORKFLOWS / "install_import_audit.py", site / "_install_import_audit.py")
    for name in ("torch", "transformers", "onnxruntime"):
        (site / "fakes" / name).mkdir(parents=True)
        (site / "fakes" / name / "__init__.py").write_text("")
    (site / "sitecustomize.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'fakes'))\n"
        "import _install_import_audit\n"
    )
    log = tmp_path / "imports.log"
    clean = {key: value for key, value in os.environ.items() if not key.startswith("INSTALL_AUDIT")}
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={
            **clean,
            "PYTHONPATH": str(site),
            "INSTALL_AUDIT_LOG": str(log),
            "INSTALL_AUDIT_ROLE": "probe",
            **env,
        },
        check=True,
        timeout=60,
    )
    return log.read_text(encoding="utf-8").splitlines()


def test_the_audit_logs_each_forbidden_import_and_the_allowed_list_exempts_one(
    tmp_path: Path,
) -> None:
    lines = _audited_run(
        tmp_path,
        "import importlib, subprocess, sys\n"
        "import torch\n"
        "importlib.import_module('transformers')\n"
        "import onnxruntime\n"
        "subprocess.run([sys.executable, '-c', 'import torch'], check=True)\n",
        INSTALL_AUDIT_ALLOW="onnxruntime",
    )

    events = [line.split(" ", 2)[2] for line in lines]
    assert events[0] == "probe start "
    assert "probe import torch import-statement" in events
    assert "probe import transformers importlib.import_module" in events
    assert not [event for event in events if "onnxruntime" in event]
    assert "subprocess start " in events
    assert "subprocess import torch import-statement" in events
    found = check_import_audit.problems(lines, ["probe"], None)
    assert [problem.split(" (")[0] for problem in found] == [
        "heavy module torch imported by the probe process " + lines[0].split()[0],
        "heavy module transformers imported by the probe process " + lines[0].split()[0],
        *[
            f"heavy module torch imported by the subprocess process {line.split()[0]}"
            for line in lines
            if line.endswith("subprocess import torch import-statement")
        ],
    ]


def test_without_an_allowed_list_onnxruntime_is_forbidden(tmp_path: Path) -> None:
    lines = _audited_run(tmp_path, "import onnxruntime\n")

    assert any(line.endswith("probe import onnxruntime import-statement") for line in lines)


@pytest.mark.parametrize("script", INSTALL_CHECKS)
def test_both_install_checks_install_the_shared_audit_instead_of_a_copy(script: str) -> None:
    text = (WORKFLOWS / script).read_text(encoding="utf-8")

    assert '"$repo_root/scripts/workflows/install_import_audit.py"' in text
    assert '"$repo_root/scripts/workflows/check_import_audit.py"' in text
    assert "--worker-of probe" in text
    assert "addaudithook" not in text


def test_the_medium_check_allows_only_onnxruntime_and_writes_the_model_outside_its_venv() -> None:
    text = (WORKFLOWS / "check_medium_onnx_install.sh").read_text(encoding="utf-8")

    assert "export INSTALL_AUDIT_ALLOW=onnxruntime\n" in text
    assert text.count("INSTALL_AUDIT_ALLOW") == 1
    assert '"$work_dir/build-venv/bin/python" -I -B "$repo_root/scripts/workflows/' in text
    assert "write_medium_onnx_stand_in.py" in text
    assert '"ser[medium-onnx] @ ${wheels[0]}"' in text
    assert 'isolation="inline"' in text and 'isolation="worker"' in text
    # A spawned worker imports the probe as __mp_main__ and must not rerun it.
    assert 'if __name__ == "__main__":\n    main()\nPY\n' in text


def test_the_stand_in_writer_writes_the_contract_fixture_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.suites.contract._onnx_graph import medium_graph_bytes

    from ser._internal.models.artifact_safe import verify_artifact

    writer = _load("write_medium_onnx_stand_in")
    monkeypatch.setattr(sys, "path", list(sys.path))

    assert writer.main([str(REPO_ROOT), str(tmp_path / "out")]) == 0

    graph = (tmp_path / "out" / "encoder.onnx").read_bytes()
    assert graph == medium_graph_bytes()
    head = verify_artifact((tmp_path / "out" / "head.ser").read_bytes())
    assert head.profile == "medium"
    assert head.encoder_runtime is not None
    assert head.encoder_runtime.onnx_sha256 == hashlib.sha256(graph).hexdigest()
    assert head.encoder_runtime.onnx_size_bytes == len(graph)
