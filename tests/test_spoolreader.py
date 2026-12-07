"""The spool read on as it grows (hands.sessions.spoolreader) and its records parsed and answered (hands.sessions.spool),
on a spool directory the test writes, woken by the test."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import override

import pytest

from hands.core.session import SessionId
from hands.sessions.payload import Payload, Rejected
from hands.sessions.processes import Pid
from hands.sessions.spool import (
    Heard,
    Spooled,
    Unheard,
    answer,
    offer_title,
    parse_record,
    title,
    whole_lines,
    withdraw_title,
    withdraw_titles,
)
from hands.sessions.spoolreader import Changes, DirectoryChanges, follow

SID = "0f1e2d3c-aaaa-bbbb-cccc-000000000003"


def record(n: int) -> bytes:
    return (
        b"\n"
        + json.dumps({"pid": 4242, "fritter": None, "reply": None, "given": None, "hook": {"n": n}}).encode()
        + b"\n"
    )


class Woken(Changes):
    """The spool's changes as the test says them."""

    def __init__(self) -> None:
        self._changed = asyncio.Event()

    def wake(self) -> None:
        self._changed.set()

    @override
    async def changed(self) -> None:
        await self._changed.wait()
        self._changed.clear()


class Following:
    """`follow` on a spool: what it folded as past, and what it heard live, each as the number its hook carries."""

    def __init__(self, spool: Path) -> None:
        self.spool = spool
        self.changes = Woken()
        self.past: list[object] = []
        self.live: list[object] = []
        self._heard = asyncio.Event()

    def fold(self, spooled: Spooled, _at: float) -> None:
        self.past.append(_number(spooled))

    async def hear(self, spooled: Spooled, _at: float) -> None:
        self.live.append(_number(spooled))
        self._heard.set()

    def append(self, data: bytes, session: str = SID) -> None:
        with (self.spool / f"{session}.jsonl").open("ab") as events:
            _ = events.write(data)
        self.changes.wake()

    async def heard(self, count: int) -> None:
        while len(self.live) < count:
            await self._heard.wait()
            self._heard.clear()


def _number(spooled: Spooled) -> object:
    match spooled:
        case Heard(hook=hook):
            return hook.fields["n"]
        case Unheard(reply=reply):
            return reply.name


@asynccontextmanager
async def following(spool: Path) -> AsyncGenerator[Following]:
    await asyncio.to_thread(spool.mkdir, exist_ok=True)
    reading = Following(spool)
    caught_up = asyncio.Event()
    task = asyncio.create_task(follow(spool, reading.changes, reading.fold, reading.hear, caught_up))
    try:
        caught = asyncio.ensure_future(caught_up.wait())
        _ = await asyncio.wait({caught, task}, return_when=asyncio.FIRST_COMPLETED)
        _ = caught.cancel()
        if task.done():
            task.result()
        yield reading
    finally:
        _ = task.cancel()
        _ = await asyncio.gather(task, return_exceptions=True)


async def test_a_record_is_heard_only_once_it_is_whole(tmp_path: Path) -> None:
    async with following(tmp_path) as reading:
        whole = record(1)
        reading.append(whole[:20])
        reading.append(whole[20:] + record(2)[:-1])
        await reading.heard(1)
        assert reading.live == [1]
        reading.append(b"\n")
        await reading.heard(2)
    assert reading.live == [1, 2]


async def test_what_was_there_as_reading_began_is_past_and_what_comes_after_is_live(tmp_path: Path) -> None:
    _ = (tmp_path / f"{SID}.jsonl").write_bytes(record(1) + record(2) + record(3)[:-1])
    async with following(tmp_path) as reading:
        assert reading.past == [1, 2]
        # The record still being appended as reading began ends after that: it is live.
        reading.append(b"\n")
        await reading.heard(1)
    assert (reading.past, reading.live) == ([1, 2], [3])


async def test_a_restarted_reader_reads_on_from_where_it_left_off_folding_what_it_missed(tmp_path: Path) -> None:
    async with following(tmp_path) as reading:
        reading.append(record(1))
        await reading.heard(1)
    with (tmp_path / f"{SID}.jsonl").open("ab") as events:
        _ = events.write(record(2))
    async with following(tmp_path) as again:
        assert again.past == [2]
        again.append(record(3))
        await again.heard(1)
    assert again.live == [3]


async def test_each_session_is_heard_in_its_own_order_beside_the_others(tmp_path: Path) -> None:
    other = "0f1e2d3c-aaaa-bbbb-cccc-0000000000f0"
    async with following(tmp_path) as reading:
        reading.append(record(1))
        reading.append(record(10), other)
        reading.append(record(2))
        reading.append(record(11), other)
        await reading.heard(4)
    assert [n for n in reading.live if isinstance(n, int) and n < 10] == [1, 2]
    assert [n for n in reading.live if isinstance(n, int) and n >= 10] == [10, 11]


async def test_a_pruned_file_begun_again_by_its_session_is_read_from_its_start(tmp_path: Path) -> None:
    async with following(tmp_path) as reading:
        reading.append(record(1) + record(2))
        await reading.heard(2)
        # The script pruned it, a week unwritten, and the session's next hook began it again.
        (tmp_path / f"{SID}.jsonl").unlink()
        reading.changes.wake()
        reading.append(record(3))
        await reading.heard(3)
    assert reading.live == [1, 2, 3]


async def test_a_line_that_is_no_record_is_passed(tmp_path: Path) -> None:
    async with following(tmp_path) as reading:
        reading.append(b'\n{"pid": 4242, "hook": {"n"' + record(2))
        await reading.heard(1)
    assert reading.live == [2]


async def test_a_reader_that_fails_ends_the_follower_with_its_error(tmp_path: Path) -> None:
    async def fails(_spooled: Spooled, _at: float) -> None:
        raise RuntimeError("the hearing broke")

    changes = Woken()
    caught_up = asyncio.Event()
    task = asyncio.create_task(follow(tmp_path, changes, lambda _s, _a: None, fails, caught_up))
    await caught_up.wait()
    await asyncio.to_thread((tmp_path / f"{SID}.jsonl").write_bytes, record(1))
    changes.wake()
    with pytest.raises(RuntimeError, match="the hearing broke"):
        await task


async def test_the_directory_is_heard_to_change_as_a_record_s_staged_file_is_removed(tmp_path: Path) -> None:
    changes = DirectoryChanges(tmp_path)
    try:
        staged = tmp_path / ".1.line"
        _ = staged.write_text("x")
        staged.unlink()
        await changes.changed()
    finally:
        changes.close()


def test_whole_lines_are_those_with_their_newline_and_blank_ones_are_none() -> None:
    assert whole_lines(b"\na\n\nb\nc") == ([(b"a", 3), (b"b", 6)], 6)
    assert whole_lines(b"") == ([], 0)


def test_a_record_names_its_hook_s_process_fritter_reply_and_the_name_it_gave(tmp_path: Path) -> None:
    named = {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "sessionTitle": "x"}}
    line = json.dumps(
        {"pid": 4242, "fritter": "/tmp/f.sock", "reply": f"{SID}.7.reply", "given": named, "hook": {"a": 1}}
    )
    assert parse_record(tmp_path, line.encode()) == Heard(
        Pid(4242), Path("/tmp/f.sock"), tmp_path / f"{SID}.7.reply", named, Payload({"a": 1})
    )
    assert parse_record(tmp_path, b'{"unheard": "s.7.reply"}') == Unheard(tmp_path / "s.7.reply")


@pytest.mark.parametrize(
    "line",
    [
        b'{"pid": 4242, "hook": {"a"',
        b'{"pid": 0, "fritter": null, "reply": null, "given": null, "hook": {}}',
        b'{"pid": 1, "fritter": null, "reply": "../../etc/x.reply", "given": null, "hook": {}}',
        b'{"pid": 1, "fritter": null, "reply": "a.fifo", "given": null, "hook": {}}',
    ],
    ids=["torn", "no process", "a reply outside the spool", "a reply that is no fifo"],
)
def test_a_line_that_is_no_record_is_refused(tmp_path: Path, line: bytes) -> None:
    with pytest.raises(Rejected):
        _ = parse_record(tmp_path, line)


def test_an_empty_fritter_address_is_no_address(tmp_path: Path) -> None:
    line = b'{"pid": 1, "fritter": "", "reply": null, "given": null, "hook": {}}'
    spooled = parse_record(tmp_path, line)
    assert isinstance(spooled, Heard)
    assert spooled.fritter is None


def waiting_fifo(tmp_path: Path) -> tuple[Path, int]:
    fifo = tmp_path / f"{SID}.1.reply"
    os.mkfifo(fifo)
    return fifo, os.open(fifo, os.O_RDWR | os.O_NONBLOCK)


def test_an_answer_reaches_the_hook_waiting_on_its_fifo_as_one_line(tmp_path: Path) -> None:
    fifo, descriptor = waiting_fifo(tmp_path)
    try:
        assert answer(fifo, {"behavior": "allow"})
        assert answer(fifo, None)
        assert os.read(descriptor, 1024) == b'{"behavior": "allow"}\n\n'
    finally:
        os.close(descriptor)


def test_an_answer_to_a_hook_that_is_gone_reaches_nothing(tmp_path: Path) -> None:
    fifo, descriptor = waiting_fifo(tmp_path)
    os.close(descriptor)
    assert not answer(fifo, {"behavior": "allow"})
    fifo.unlink()
    assert not answer(fifo, {"behavior": "allow"})


def test_a_name_left_for_a_prompt_is_taken_back_alone_or_with_every_other(tmp_path: Path) -> None:
    session, other = SessionId(SID), SessionId("0f1e2d3c-aaaa-bbbb-cccc-0000000000f0")
    offer_title(tmp_path, session, {"sessionTitle": "a"})
    assert json.loads(title(tmp_path, session).read_text()) == {"sessionTitle": "a"}
    withdraw_title(tmp_path, session)
    assert not title(tmp_path, session).exists()
    offer_title(tmp_path, session, {"sessionTitle": "a"})
    offer_title(tmp_path, other, {"sessionTitle": "b"})
    withdraw_titles(tmp_path)
    assert list(tmp_path.iterdir()) == []
