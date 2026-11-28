"""Output staging and bounded reads (ADR 0003, decision 4)."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.suites.unit.bench._pending import PENDING

from ser._internal.bench.errors import BundleError, OutputExistsError
from ser._internal.bench.files import read_regular_file, staged_output, write_files


@PENDING
def test_output_appears_only_on_success(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with staged_output(out) as staging:
        assert staging == tmp_path / "run.incomplete"
        write_files(staging, {"report.json": b"{}\n", "predictions/model.jsonl": b""})
        assert not out.exists()
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == [
        "predictions",
        "predictions/model.jsonl",
        "report.json",
    ]
    assert not (tmp_path / "run.incomplete").exists()


class _Boom(Exception):
    pass


@PENDING
def test_a_failure_leaves_nothing(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(_Boom), staged_output(out) as staging:
        write_files(staging, {"report.json": b"{}\n"})
        raise _Boom
    assert list(tmp_path.iterdir()) == []


@PENDING
@pytest.mark.parametrize("existing", ["run", "run.incomplete"])
def test_an_existing_output_is_refused_untouched(tmp_path: Path, existing: str) -> None:
    (tmp_path / existing).mkdir()
    (tmp_path / existing / "keep").write_bytes(b"x")
    with pytest.raises(OutputExistsError), staged_output(tmp_path / "run"):
        pass
    assert (tmp_path / existing / "keep").read_bytes() == b"x"


@PENDING
@pytest.mark.parametrize("relative", ["/etc/hostname", "../outside", "a/../b", "./a"])
def test_paths_leaving_the_root_are_refused(tmp_path: Path, relative: str) -> None:
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, relative)
    assert caught.value.code == "bundle_invalid"


@PENDING
def test_a_missing_file_is_unreadable(tmp_path: Path) -> None:
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "absent.wav")
    assert caught.value.code == "bundle_unreadable"
