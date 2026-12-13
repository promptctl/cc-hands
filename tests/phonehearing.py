"""What a phone sends hands, cut into clips by a real clip owner whose latency observer tells the phone's page what became of
each: the one harness the phone's tests hear a call through."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from conftest import running
from test_clipowner import Heeding, Scripted

from hands.clock import Clock
from hands.sessions.audit import Entry
from hands.voice.clipowner import ClipOwner
from hands.voice.floorcontrol import GatedAudio, GateWritten
from hands.voice.latency import LatencyObserver
from hands.voice.phone import Phone


class AtThePhone(Protocol):
    """hands at a phone: the pipeline's input from the gate the phone moves, the one record hands keeps, and the phone,
    which tells its page."""

    @property
    def received(self) -> asyncio.Queue[GateWritten | GatedAudio]: ...

    @property
    def recorded(self) -> list[Entry]: ...

    @property
    def phone(self) -> Phone: ...


@dataclass
class Heard:
    """What the pipeline was given, in order, and the listener, which keeps what each clip opened with."""

    given: list[GateWritten | GatedAudio]
    heeding: Heeding


@asynccontextmanager
async def hearing(hands: AtThePhone, clock: Clock, transcriber: Scripted) -> AsyncGenerator[Heard]:
    """The pipeline's input fed, until the block ends, to a clip owner on `clock` that transcribes each clip it sends as
    `transcriber` says."""
    heeding = Heeding("kept")
    owner = ClipOwner(clock, transcriber, (heeding,), hands.recorded.append)
    given: list[GateWritten | GatedAudio] = []
    ended = asyncio.Event()
    # [LAW:no-silent-failure] the feed and the check run in a task group: either failing ends the test with its error at
    # once, never leaving it waiting on frames that stopped coming or on what an error stopped.
    async with (
        running([owner], [LatencyObserver(clock, owner, hands.phone.tell)]) as run,
        asyncio.TaskGroup() as group,
    ):

        async def feed() -> None:
            while True:
                given.append(await hands.received.get())
                await run.worker.queue_frame(given[-1])

        async def checked() -> None:
            # [LAW:single-enforcer] the one check that the pipeline raised nothing, made as it raises or as the block ends.
            await run.bell.until(lambda: bool(run.errors) or ended.is_set())
            # A helper's assert is not rewritten by pytest, so it says what it saw itself.
            assert run.errors == [], f"the pipeline raised {run.errors}"

        feeding = group.create_task(feed())
        _ = group.create_task(checked())
        try:
            yield Heard(given, heeding)
        finally:
            _ = feeding.cancel()
            ended.set()
            run.bell.ring()
