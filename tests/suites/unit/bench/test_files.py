"""Output staging and bounded reads (ADR 0003, decision 4)."""

from __future__ import annotations

import errno
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ser._internal.bench import files
from ser._internal.bench.errors import BenchError, BundleError, OutputExistsError
from ser._internal.bench.files import read_regular_file, staged_output, write_files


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


def test_a_failure_leaves_nothing(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.raises(_Boom), staged_output(out) as staging:
        write_files(staging, {"report.json": b"{}\n"})
        raise _Boom
    assert list(tmp_path.iterdir()) == []


def test_a_failure_removes_only_the_directories_this_call_made(tmp_path: Path) -> None:
    (tmp_path / "already-here").mkdir()
    out = tmp_path / "missing" / ".." / "already-here" / "out"
    with pytest.raises(_Boom), staged_output(out):
        raise _Boom
    assert [p.name for p in tmp_path.iterdir()] == ["already-here"]


@pytest.mark.parametrize("out", ["sealed/out", "n" * 300], ids=["no-search", "name-too-long"])
def test_a_name_the_filesystem_will_not_look_up_is_unwritable(tmp_path: Path, out: str) -> None:
    (tmp_path / "sealed").mkdir()
    (tmp_path / "sealed").chmod(0o000)
    try:
        with pytest.raises(BenchError) as refusal, staged_output(tmp_path / out):
            pass
    finally:
        (tmp_path / "sealed").chmod(0o755)
    assert refusal.value.code == "output_unwritable"
    assert [p.name for p in tmp_path.iterdir()] == ["sealed"]


@pytest.mark.parametrize("made", ["new", "new/parent", "new/parent/out.incomplete"])
def test_an_interrupt_right_after_a_directory_is_made_leaves_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, made: str
) -> None:
    make = os.mkdir

    def interrupted(path: str | os.PathLike[str], *args: Any, **kwargs: Any) -> None:
        make(path, *args, **kwargs)
        if Path(path) == tmp_path / made:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "mkdir", interrupted)
    with pytest.raises(KeyboardInterrupt), staged_output(tmp_path / "new" / "parent" / "out"):
        pass
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("existing", ["run", "run.incomplete"])
def test_an_existing_output_is_refused_untouched(tmp_path: Path, existing: str) -> None:
    (tmp_path / existing).mkdir()
    (tmp_path / existing / "keep").write_bytes(b"x")
    with pytest.raises(OutputExistsError), staged_output(tmp_path / "run"):
        pass
    assert (tmp_path / existing / "keep").read_bytes() == b"x"


@pytest.mark.parametrize("relative", ["/etc/hostname", "../outside", "a/../b", "./a"])
def test_paths_leaving_the_root_are_refused(tmp_path: Path, relative: str) -> None:
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, relative)
    assert caught.value.code == "bundle_invalid"


def test_a_missing_file_is_unreadable(tmp_path: Path) -> None:
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "absent.wav")
    assert caught.value.code == "bundle_unreadable"


def test_a_file_over_its_read_budget_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f").write_bytes(b"0123456789")
    assert read_regular_file(tmp_path, "f", limit=10) == b"0123456789"
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "f", limit=9)
    assert caught.value.code == "bundle_invalid"
    monkeypatch.setattr(files, "MAX_FILE_BYTES", 9)
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "f")
    assert caught.value.code == "bundle_invalid"


def test_the_budget_holds_while_reading_not_only_on_the_reported_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f").write_bytes(b"0123456789")
    real = os.fstat

    def growing(fd: int) -> os.stat_result:
        st = real(fd)
        return os.stat_result((*st[:6], 0, *st[7:10]))

    monkeypatch.setattr(os, "fstat", growing)
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "f", limit=4)
    assert caught.value.code == "bundle_invalid"


def _swap_on_first_open(monkeypatch: pytest.MonkeyPatch, swap: Callable[[], None]) -> None:
    real = os.open
    done = False

    def opening(*args: Any, **kwargs: Any) -> int:
        nonlocal done
        if not done:
            done = True
            swap()
        return real(*args, **kwargs)

    monkeypatch.setattr(os, "open", opening)


def test_a_directory_swapped_for_a_link_during_the_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, outside = tmp_path / "root", tmp_path / "outside"
    (root / "a").mkdir(parents=True)
    outside.mkdir()
    (root / "a" / "f").write_bytes(b"inside")
    (outside / "f").write_bytes(b"outside")

    def swap() -> None:
        (root / "a").rename(root / "a-old")
        (root / "a").symlink_to(outside, target_is_directory=True)

    _swap_on_first_open(monkeypatch, swap)
    with pytest.raises(BundleError) as caught:
        read_regular_file(root, "a/f")
    assert caught.value.code == "bundle_invalid"


def test_a_file_swapped_for_a_fifo_during_the_read_is_refused_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "f"
    target.write_bytes(b"x")

    def swap() -> None:
        target.unlink()
        os.mkfifo(target)

    _swap_on_first_open(monkeypatch, swap)
    outcome: list[BaseException | bytes] = []

    def read() -> None:
        try:
            outcome.append(read_regular_file(tmp_path, "f"))
        except BaseException as error:  # noqa: BLE001 - reported to the test thread
            outcome.append(error)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout=5)
    blocked = reader.is_alive()
    if blocked:
        os.close(os.open(target, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(timeout=5)
    assert not blocked, "the read blocked on a FIFO"
    assert isinstance(outcome[0], BundleError)
    assert outcome[0].code == "bundle_unreadable"


@pytest.mark.parametrize("relative", ["C:plain.wav", "a\x01b", "a\\b", "cafe\u0301"])
def test_a_path_breaking_a_lexical_rule_is_refused_before_it_is_opened(
    tmp_path: Path, relative: str
) -> None:
    (tmp_path / relative).write_bytes(b"x")
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, relative)
    assert caught.value.code == "bundle_invalid"


@pytest.mark.parametrize("call", ["fstat", "read"])
def test_a_failed_stat_or_read_on_the_open_file_is_the_refusal_of_a_failed_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    (tmp_path / "f").write_bytes(b"x")

    def failing(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EIO, "input/output error")

    with monkeypatch.context() as patch, pytest.raises(BundleError) as caught:
        patch.setattr(os, call, failing)
        read_regular_file(tmp_path, "f")
    assert (caught.value.code, caught.value.check) == ("bundle_unreadable", "files")


@pytest.mark.parametrize("missing", ["supports_dir_fd", "O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"])
def test_a_platform_without_descriptor_relative_opens_is_refused_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    (tmp_path / "f").write_bytes(b"x")
    if missing == "supports_dir_fd":
        monkeypatch.setattr(os, "supports_dir_fd", set())
    else:
        monkeypatch.delattr(os, missing)
    with pytest.raises(BundleError) as caught:
        read_regular_file(tmp_path, "f")
    assert (caught.value.code, caught.value.check) == ("bundle_unreadable", "files")
    assert "platform" in str(caught.value)
