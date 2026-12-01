"""How each hook posted to the home's socket is answered, with no socket bound (server.hook_answers): in make check."""

import asyncio
from pathlib import Path

from conftest import new_sessions

from hands.sessions.audit import Entry
from hands.sessions.home import Home
from hands.sessions.names import Unnamed
from hands.sessions.reader import Reader
from hands.sessions.server import hook_answers
from hands.sessions.tail import Tails
from hands.sessions.wide import WideEvent
from hands.tasks import cancel_and_wait
from hands.virtualclock import VirtualClock


async def test_a_hook_cancelled_as_its_body_is_read_is_still_one_event(tmp_path: Path) -> None:
    entries: list[Entry] = []
    registry = new_sessions(clock=VirtualClock())
    answers = hook_answers(
        Home(tmp_path),
        registry,
        Unnamed(),
        entries.append,
        Reader(registry, Tails(registry), registry.apply),
        lambda: None,
    )
    reading = asyncio.Event()

    async def posted() -> bytes:
        # Claude Code killed the hook as it posted: the rest of its body never arrives.
        reading.set()
        await asyncio.Event().wait()
        return b""

    answering = asyncio.ensure_future(answers(posted))
    await reading.wait()
    await cancel_and_wait(answering)
    # [LAW:nothing-unseen] the hook's event is open from before its body is read.
    assert [(each.event, each.outcome) for each in entries if isinstance(each, WideEvent)] == [("hook", "cancelled")]
