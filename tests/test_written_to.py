"""A file's writes as the kernel says them (hands.darwin.written_to), on a file of the test's own: done once anything is in
it, written before its watch was armed or after, and the file and its watch let go of once it is done or cancelled."""

import os
from pathlib import Path

import pytest
from conftest import settled

from hands.darwin import written_to


def _open() -> int:
    """How many descriptors this process holds open."""
    return len(os.listdir("/dev/fd"))


async def test_a_file_written_before_its_watch_is_armed_is_heard_at_once_and_let_go_of(tmp_path: Path) -> None:
    _ = (armed := tmp_path / "armed").write_text("armed\n")
    before = _open()
    written = written_to(armed)
    assert written.done()
    await settled()
    assert _open() == before


async def test_a_file_written_once_its_watch_is_armed_is_heard_as_the_loop_reads_the_kernels_word_and_let_go_of(
    tmp_path: Path,
) -> None:
    (armed := tmp_path / "armed").touch()
    before = _open()
    written = written_to(armed)
    await settled()
    assert not written.done()
    with armed.open("a") as file:
        _ = file.write("armed\n")
    await written
    await settled()
    assert _open() == before


async def test_a_watch_cancelled_before_anything_is_written_lets_go_of_the_file(tmp_path: Path) -> None:
    (armed := tmp_path / "armed").touch()
    before = _open()
    _ = written_to(armed).cancel()
    await settled()
    assert _open() == before


def test_a_file_that_is_not_there_is_never_watched(tmp_path: Path) -> None:
    before = _open()
    with pytest.raises(FileNotFoundError):
        _ = written_to(tmp_path / "armed")
    assert _open() == before
