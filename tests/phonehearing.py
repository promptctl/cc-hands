"""What a phone sends hands, cut into clips by a real clip owner whose observer tells the phone's page what became of each,
as the daemon wires them (`hands.voice.pipeline`): the one harness the phone's tests hear a call through."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from conftest import Running, running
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
    """What the pipeline was given, in order; the listener, which keeps what each clip opened with; and the run."""

    given: list[GateWritten | GatedAudio]
    heeding: Heeding
    run: Running


@asynccontextmanager
async def hearing(hands: AtThePhone, clock: Clock, transcriber: Scripted) -> AsyncGenerator[Heard]:
    """The pipeline's input fed, until the block ends, to a clip owner on `clock` that transcribes each clip it sends as
    `transcriber` says."""
    heeding = Heeding("kept")
    owner = ClipOwner(clock, transcriber, (heeding,), hands.recorded.append)
    given: list[GateWritten | GatedAudio] = []
    # [LAW:no-silent-failure] the feed runs in a task group, so a feed that fails ends the test with its error and never
    # leaves it waiting on frames that stopped coming.
    async with (
        running([owner], [LatencyObserver(clock, owner, hands.phone.tell)]) as run,
        asyncio.TaskGroup() as group,
    ):

        async def feed() -> None:
            while True:
                given.append(await hands.received.get())
                await run.worker.queue_frame(given[-1])

        feeding = group.create_task(feed())
        try:
            yield Heard(given, heeding, run)
        finally:
            _ = feeding.cancel()
    # An error the pipeline raised fails the test that heard it, though nothing the test waited on was waiting for it.
    assert run.errors == []
