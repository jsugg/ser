"""``make test-release-gate`` fails while any ``release_pending`` check is skipped.

The gate's own mechanism is checked here, on the release checks alone: run with
``--release-gate``, each pending check is reported as a failure that names what it
waits for, and the run fails.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from tests.suites.contract._support import clean_environment

_CONTRACT_DIR = Path(__file__).parent
PENDING = (
    "test_u01_import.py::test_a_clean_install_with_the_core_dependencies_gives_a_usable_analyser",
    "test_u07_latency.py::test_p95_processing_time_on_the_reference_machine_is_at_most_half_the_audio_length",
    "test_u08_memory.py::test_the_release_default_model_peaks_within_one_gigabyte",
)


def test_the_release_gate_fails_for_each_pending_release_check() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rf",
            "-p",
            "no:cacheprovider",
            "-m",
            "release_pending",
            "--release-gate",
            str(_CONTRACT_DIR),
        ],
        cwd=_CONTRACT_DIR.parents[2],
        env=clean_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    failed = sorted(
        line.split()[1].split("/")[-1]
        for line in result.stdout.splitlines()
        if line.startswith("FAILED ")
    )
    assert result.returncode == 1, result.stdout[-1000:]
    assert failed == sorted(PENDING)
    assert result.stdout.count("release gate: needs ") == len(PENDING)
