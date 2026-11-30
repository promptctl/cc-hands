"""The doorbell a test waits on another party's change by: it looks again when rung, and at no other time."""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import settled
from doorbell import Doorbell, Watch


async def test_a_wait_on_a_condition_that_already_holds_returns_at_once() -> None:
    await Doorbell().until(lambda: True)


async def test_a_wait_looks_again_at_each_ring_and_ends_at_the_ring_that_finds_the_condition_held() -> None:
    bell, seen = Doorbell(), list[int]()
    waiting = asyncio.create_task(bell.until(lambda: seen.append(len(seen)) is None and len(seen) > 2))
    await settled()
    assert seen == [0]
    for _ in range(2):
        bell.ring()
        await settled()
    assert (waiting.done(), seen) == (True, [0, 1, 2])


async def test_a_wait_that_nothing_rings_is_still_waiting() -> None:
    waiting = asyncio.create_task(Doorbell().until(lambda: False))
    await settled()
    assert not waiting.done()
    waiting.cancel()


async def test_a_sink_rings_after_what_it_was_given_is_kept() -> None:
    bell, kept = Doorbell(), list[str]()
    waiting = asyncio.create_task(bell.until(lambda: kept == ["a"]))
    await settled()
    bell.after(kept.append)("a")
    await waiting


async def test_a_cancelled_wait_is_not_rung(tmp_path: Path) -> None:
    bell = Doorbell()
    waiting = asyncio.create_task(bell.until(lambda: False))
    await settled()
    waiting.cancel()
    await settled()
    bell.ring()


async def test_a_watch_is_rung_by_a_file_made_written_replaced_and_removed_beneath_its_root(tmp_path: Path) -> None:
    (tmp_path / "kept").mkdir()
    with Watch(tmp_path) as watch:
        (tmp_path / "kept" / "deep").mkdir()
        await watch.until((tmp_path / "kept" / "deep").exists)
        made = tmp_path / "kept" / "deep" / "made"
        made.write_text("")
        await watch.until(made.exists)
        # Written to, in a file made after the watch began: the file itself is watched from the moment it exists.
        with made.open("a") as file:
            file.write("one\n")
            file.flush()
            await watch.until(lambda: made.read_text() == "one\n")
            file.write("two\n")
            file.flush()
            await watch.until(lambda: made.read_text() == "one\ntwo\n")
        # Replaced whole, as a file written through a rename is: the path names another file, which is watched in turn.
        replacement = tmp_path / "kept" / "deep" / "made.tmp"
        replacement.write_text("new\n")
        os.replace(replacement, made)
        await watch.until(lambda: made.read_text() == "new\n")
        with made.open("a") as file:
            file.write("more\n")
        await watch.until(lambda: made.read_text() == "new\nmore\n")
        made.unlink()
        await watch.until(lambda: not made.exists())


@pytest.mark.outside
async def test_a_watch_says_a_process_has_exited_whether_it_exited_before_it_was_asked_or_after() -> None:
    child = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import sys; sys.stdin.read()", stdin=subprocess.PIPE
    )
    assert child.stdin is not None
    with Watch() as watch:
        exited = watch.exited(child.pid)
        await settled()
        assert not exited.done()
        child.stdin.close()
        await exited
        await child.wait()
        assert watch.exited(child.pid) is exited
        # A pid with nothing at it, as one that is gone and reaped is: exited already.
        await watch.exited(child.pid + 100000)
